using System;
using SkiaSharp;

namespace KononectStudioHw.Shaders;

public enum DepthColormapMode
{
    Turbo = 0,
    Inferno = 1,
    Viridis = 2,
    Bone = 3,
}

/// <summary>
/// Hardware GPU fragment shaders (<see cref="SKRuntimeEffect"/> in SkSL) for zero-CPU-colorization
/// 16-bit depth visualization and RGB-D stereo alignment overlay.
///
/// Key architecture:
/// - Raw 16-bit millimeter depth (640x480 uint16 = 614 KB) is uploaded unmodified to GPU as <c>SKColorType.Rg88</c>
///   (DXGI_FORMAT_R8G8_UNORM / GL_RG8). Byte 0 (low) -> R, Byte 1 (high) -> G.
/// - Fragment shader snaps coordinates to exact texel centers (<c>floor(uv) + 0.5</c>) to guarantee bit-exact
///   16-bit reconstruction (<c>d_mm = lo + hi * 256</c>) even under arbitrary scaling.
/// - Colormap evaluation (Turbo/Inferno/Viridis/Bone), Z-range clipping, invalid-hole masking, and
///   Kinect stereo IR->RGB parallax alignment run 100% on GPU shader cores (ZERO CPU pixel loops!).
/// </summary>
public sealed class RgbdGpuShaders : IDisposable
{
    private const string SharedColormapsSksl = @"
float3 turboColormap(float x) {
    float4 kRedVec4   = float4(0.13572138, 4.61539260, -42.66032258, 132.13108234);
    float4 kGreenVec4 = float4(0.09140261, 2.19418839,   4.84296658, -14.18503333);
    float4 kBlueVec4  = float4(0.10667330, 12.64194608, -60.58204836, 110.36276771);
    float2 kRedVec2   = float2(-152.94239396, 59.28637943);
    float2 kGreenVec2 = float2(   4.27729857,  2.82956604);
    float2 kBlueVec2  = float2( -89.90310912, 27.34824973);
    x = clamp(x, 0.0, 1.0);
    float4 v4 = float4(1.0, x, x * x, x * x * x);
    float2 v2 = v4.zw * v4.z;
    return clamp(float3(
        dot(v4, kRedVec4)   + dot(v2, kRedVec2),
        dot(v4, kGreenVec4) + dot(v2, kGreenVec2),
        dot(v4, kBlueVec4)  + dot(v2, kBlueVec2)
    ), 0.0, 1.0);
}

float3 infernoColormap(float x) {
    x = clamp(x, 0.0, 1.0);
    float3 c0 = float3(0.0002189403691192265, 0.001651004631001012, -0.01948089843709184);
    float3 c1 = float3(0.1065134194856116,    0.5639564367884091,    3.932712388889277);
    float3 c2 = float3(11.60249308247187,    -3.972853965665698,   -15.9423941062914);
    float3 c3 = float3(-41.70399613139459,   17.43639888205313,     44.35414519872813);
    float3 c4 = float3(77.162935699427,     -33.40235894210092,    -81.80730925738993);
    float3 c5 = float3(-71.31942824499214,   32.62606426397723,     73.20951985803202);
    float3 c6 = float3(25.13112622477341,   -12.24266895238567,    -23.07032500287172);
    return clamp(c0 + x * (c1 + x * (c2 + x * (c3 + x * (c4 + x * (c5 + x * c6))))), 0.0, 1.0);
}

float3 viridisColormap(float x) {
    x = clamp(x, 0.0, 1.0);
    float3 c0 = float3(0.2777273272234177, 0.005407344544966578, 0.3340998053353061);
    float3 c1 = float3(0.1050930431085774, 1.404613529898575,    1.384590162594685);
    float3 c2 = float3(-0.3308618287255563, 0.214847559468213,   0.09509516302823659);
    float3 c3 = float3(-4.634230498983486, -5.799100973351585, -19.33244095627987);
    float3 c4 = float3(6.228269936347081,  14.17993336680509,   56.69055260068105);
    float3 c5 = float3(4.776384997670288, -13.74514537774601,  -65.35303263337234);
    float3 c6 = float3(-5.435455855934631,  4.645852612178535,  26.3124352495832);
    return clamp(c0 + x * (c1 + x * (c2 + x * (c3 + x * (c4 + x * (c5 + x * c6))))), 0.0, 1.0);
}

float3 boneColormap(float x) {
    x = clamp(x, 0.0, 1.0);
    float r = x < 0.75 ? (0.875 * x) : (1.375 * x - 0.375);
    float g = x < 0.375 ? (0.875 * x) : (x < 0.75 ? (1.208333 * x - 0.125) : (0.875 * x + 0.125));
    float b = x < 0.375 ? (1.208333 * x) : (0.875 * x + 0.125);
    return clamp(float3(r, g, b), 0.0, 1.0);
}

float3 evalDepthColormap(float t, float cmapId) {
    if (cmapId < 0.5) return turboColormap(t);
    if (cmapId < 1.5) return infernoColormap(t);
    if (cmapId < 2.5) return viridisColormap(t);
    return boneColormap(t);
}
";

    public const string DepthColorizeSksl = SharedColormapsSksl + @"
uniform shader u_depth;
uniform float2 u_rectOrigin;
uniform float2 u_rectSize;
uniform float2 u_srcSize;
uniform float u_zMin;
uniform float u_zMax;
uniform float u_cmap;
uniform float u_mirror;

float decodeDepthMeters(float2 srcPx) {
    float2 snapped = floor(clamp(srcPx, float2(0.0), u_srcSize - float2(1.0))) + float2(0.5);
    half4 raw = sample(u_depth, snapped);
    float lo = floor(float(raw.r) * 255.0 + 0.5);
    float hi = floor(float(raw.g) * 255.0 + 0.5);
    return (lo + hi * 256.0) * 0.001;
}

half4 main(float2 fragCoord) {
    float2 norm = (fragCoord - u_rectOrigin) / max(u_rectSize, float2(1.0));
    if (u_mirror > 0.5) {
        norm.x = 1.0 - norm.x;
    }
    float2 srcPx = norm * u_srcSize;
    float z = decodeDepthMeters(srcPx);

    // Invalid hole masking (0 mm or outside physical Kinect sensor envelope)
    if (z < 0.25 || z > 6.5) {
        // Kononect studio hole color BGR(20, 22, 28) -> RGB(28, 22, 20)
        return half4(28.0 / 255.0, 22.0 / 255.0, 20.0 / 255.0, 1.0);
    }

    float span = max(u_zMax - u_zMin, 0.05);
    // Near = warm/high t, Far = cool/low t (matches studio.py _fast_depth_colormap_bgr)
    float t = clamp((u_zMax - z) / span, 0.0, 1.0);
    float3 rgb = evalDepthColormap(t, u_cmap);
    return half4(rgb.r, rgb.g, rgb.b, 1.0);
}
";

    public const string StereoAlignSksl = SharedColormapsSksl + @"
uniform shader u_rgb;
uniform shader u_depth;
uniform float2 u_rectOrigin;
uniform float2 u_rectSize;
uniform float2 u_srcSize;
uniform float u_zMin;
uniform float u_zMax;
uniform float u_cmap;
uniform float u_alpha;
uniform float u_mirror;
uniform float u_dcol;
uniform float4 u_irIntr;   // (fx_ir, fy_ir, cx_ir, cy_ir)
uniform float4 u_rgbIntr;  // (fx_rgb, fy_rgb, cx_rgb, cy_rgb)
uniform float4 u_extr;     // (tx, ty, tz, unused)

float decodeDepthMeters(float2 srcPx) {
    float2 snapped = floor(clamp(srcPx, float2(0.0), u_srcSize - float2(1.0))) + float2(0.5);
    half4 raw = sample(u_depth, snapped);
    float lo = floor(float(raw.r) * 255.0 + 0.5);
    float hi = floor(float(raw.g) * 255.0 + 0.5);
    return (lo + hi * 256.0) * 0.001;
}

float2 rgbPixelToIrPixel(float2 uvRgb, float z) {
    float zSafe = max(z, 0.28);
    float xRgb = (uvRgb.x - u_rgbIntr.z) * zSafe / max(u_rgbIntr.x, 1.0);
    float yRgb = (uvRgb.y - u_rgbIntr.w) * zSafe / max(u_rgbIntr.y, 1.0);
    float xIr = xRgb - u_extr.x;
    float yIr = yRgb - u_extr.y;
    float zIr = max(zSafe - u_extr.z, 0.25);
    float uIr = (xIr * u_irIntr.x / zIr) + u_irIntr.z - 0.5 * u_dcol;
    float vIr = (yIr * u_irIntr.y / zIr) + u_irIntr.w;
    return float2(uIr, vIr);
}

half4 main(float2 fragCoord) {
    float2 norm = (fragCoord - u_rectOrigin) / max(u_rectSize, float2(1.0));
    if (u_mirror > 0.5) {
        norm.x = 1.0 - norm.x;
    }
    float2 rgbPx = norm * u_srcSize;
    half4 rgbSample = sample(u_rgb, rgbPx);

    // 2-step GPU fixed-point stereo inverse lookup (RGB pixel -> calibrated IR depth pixel)
    float zEst = decodeDepthMeters(rgbPx);
    if (zEst < 0.25 || zEst > 6.5) {
        zEst = 1.85;
    }
    float2 irPx1 = rgbPixelToIrPixel(rgbPx, zEst);
    float z1 = decodeDepthMeters(irPx1);
    float2 irPx2 = rgbPixelToIrPixel(rgbPx, (z1 >= 0.25 && z1 <= 6.5) ? z1 : zEst);
    float zFinal = decodeDepthMeters(irPx2);

    bool inBounds = irPx2.x >= 0.0 && irPx2.x < u_srcSize.x && irPx2.y >= 0.0 && irPx2.y < u_srcSize.y;
    if (!inBounds || zFinal < u_zMin || zFinal > u_zMax) {
        return half4(rgbSample.rgb, 1.0);
    }

    float span = max(u_zMax - u_zMin, 0.05);
    float t = clamp((u_zMax - zFinal) / span, 0.0, 1.0);
    float3 depthRgb = evalDepthColormap(t, u_cmap);
    float3 blended = mix(float3(rgbSample.rgb), depthRgb, clamp(u_alpha, 0.0, 1.0));
    return half4(blended.r, blended.g, blended.b, 1.0);
}
";

    public SKRuntimeEffect DepthColorizeEffect { get; }
    public SKRuntimeEffect StereoAlignEffect { get; }

    // Preallocated uniform/children containers & small float arrays -> zero GC allocations per draw
    private readonly SKRuntimeEffectUniforms _depthUniforms;
    private readonly SKRuntimeEffectChildren _depthChildren;
    private readonly SKRuntimeEffectUniforms _alignUniforms;
    private readonly SKRuntimeEffectChildren _alignChildren;
    private readonly float[] _vec2A = new float[2];
    private readonly float[] _vec2B = new float[2];
    private readonly float[] _vec2C = new float[2];
    private readonly float[] _vec4A = new float[4];
    private readonly float[] _vec4B = new float[4];
    private readonly float[] _vec4C = new float[4];

    public RgbdGpuShaders()
    {
        DepthColorizeEffect = SKRuntimeEffect.Create(DepthColorizeSksl, out string depthErr)
            ?? throw new InvalidOperationException($"DepthColorizeSksl failed to compile: {depthErr}");
        if (!string.IsNullOrEmpty(depthErr))
        {
            throw new InvalidOperationException($"DepthColorizeSksl reported error: {depthErr}");
        }

        StereoAlignEffect = SKRuntimeEffect.Create(StereoAlignSksl, out string alignErr)
            ?? throw new InvalidOperationException($"StereoAlignSksl failed to compile: {alignErr}");
        if (!string.IsNullOrEmpty(alignErr))
        {
            throw new InvalidOperationException($"StereoAlignSksl reported error: {alignErr}");
        }

        _depthUniforms = new SKRuntimeEffectUniforms(DepthColorizeEffect);
        _depthChildren = new SKRuntimeEffectChildren(DepthColorizeEffect);
        _alignUniforms = new SKRuntimeEffectUniforms(StereoAlignEffect);
        _alignChildren = new SKRuntimeEffectChildren(StereoAlignEffect);
    }

    public SKShader CreateDepthShader(
        SKShader depthTextureShader,
        SKRect destRect,
        int srcWidth,
        int srcHeight,
        float zMin,
        float zMax,
        DepthColormapMode cmap,
        bool mirror)
    {
        _vec2A[0] = destRect.Left; _vec2A[1] = destRect.Top;
        _vec2B[0] = destRect.Width; _vec2B[1] = destRect.Height;
        _vec2C[0] = srcWidth; _vec2C[1] = srcHeight;

        _depthUniforms.Reset();
        _depthUniforms["u_rectOrigin"] = _vec2A;
        _depthUniforms["u_rectSize"] = _vec2B;
        _depthUniforms["u_srcSize"] = _vec2C;
        _depthUniforms["u_zMin"] = zMin;
        _depthUniforms["u_zMax"] = zMax;
        _depthUniforms["u_cmap"] = (float)(int)cmap;
        _depthUniforms["u_mirror"] = mirror ? 1.0f : 0.0f;

        _depthChildren.Reset();
        _depthChildren["u_depth"] = depthTextureShader;

        return DepthColorizeEffect.ToShader(isOpaque: true, _depthUniforms, _depthChildren)
            ?? throw new InvalidOperationException("DepthColorizeEffect.ToShader returned null.");
    }

    public SKShader CreateStereoAlignShader(
        SKShader rgbTextureShader,
        SKShader depthTextureShader,
        SKRect destRect,
        int srcWidth,
        int srcHeight,
        float zMin,
        float zMax,
        DepthColormapMode cmap,
        float alpha,
        bool mirror,
        int dCol,
        float fxIr, float fyIr, float cxIr, float cyIr,
        float fxRgb, float fyRgb, float cxRgb, float cyRgb,
        float tx, float ty, float tz)
    {
        _vec2A[0] = destRect.Left; _vec2A[1] = destRect.Top;
        _vec2B[0] = destRect.Width; _vec2B[1] = destRect.Height;
        _vec2C[0] = srcWidth; _vec2C[1] = srcHeight;
        _vec4A[0] = fxIr; _vec4A[1] = fyIr; _vec4A[2] = cxIr; _vec4A[3] = cyIr;
        _vec4B[0] = fxRgb; _vec4B[1] = fyRgb; _vec4B[2] = cxRgb; _vec4B[3] = cyRgb;
        _vec4C[0] = tx; _vec4C[1] = ty; _vec4C[2] = tz; _vec4C[3] = 0f;

        _alignUniforms.Reset();
        _alignUniforms["u_rectOrigin"] = _vec2A;
        _alignUniforms["u_rectSize"] = _vec2B;
        _alignUniforms["u_srcSize"] = _vec2C;
        _alignUniforms["u_zMin"] = zMin;
        _alignUniforms["u_zMax"] = zMax;
        _alignUniforms["u_cmap"] = (float)(int)cmap;
        _alignUniforms["u_alpha"] = alpha;
        _alignUniforms["u_mirror"] = mirror ? 1.0f : 0.0f;
        _alignUniforms["u_dcol"] = (float)dCol;
        _alignUniforms["u_irIntr"] = _vec4A;
        _alignUniforms["u_rgbIntr"] = _vec4B;
        _alignUniforms["u_extr"] = _vec4C;

        _alignChildren.Reset();
        _alignChildren["u_rgb"] = rgbTextureShader;
        _alignChildren["u_depth"] = depthTextureShader;

        return StereoAlignEffect.ToShader(isOpaque: true, _alignUniforms, _alignChildren)
            ?? throw new InvalidOperationException("StereoAlignEffect.ToShader returned null.");
    }

    public void Dispose()
    {
        DepthColorizeEffect.Dispose();
        StereoAlignEffect.Dispose();
    }
}
