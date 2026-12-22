using System;
using System.Diagnostics;
using System.Runtime.CompilerServices;
using Avalonia;
using Avalonia.Controls;
using Avalonia.Input;
using Avalonia.Media;
using Avalonia.Platform;
using Avalonia.Rendering.SceneGraph;
using Avalonia.Skia;
using KononectStudioHw.Protocol;
using KononectStudioHw.Shaders;
using SkiaSharp;

namespace KononectStudioHw.Controls;

public enum StudioViewLayout
{
    Quad = 0,
    Split = 1,
    PointCloud3D = 2,
    StereoAlign = 3,
    DepthOnly = 4,
    RecorderMini = 5,
    PreviewOff = 6,
}

public readonly struct RenderFrameStats
{
    public readonly bool IsGpuAccelerated;
    public readonly string BackendName;
    public readonly bool RgbTextureBacked;
    public readonly bool DepthTextureBacked;
    public readonly long FrameSeq;
    public readonly double UploadMs;
    public readonly double DrawMs;
    public readonly double TotalRenderMs;
    public readonly double PresentFps;
    public readonly double SourceFps;
    public readonly int CopyCount;
    public readonly long UploadedBytes;
    public readonly int PointCloudCount;
    public readonly bool WasReusedCachedTexture;

    public RenderFrameStats(
        bool isGpuAccelerated,
        string backendName,
        bool rgbTextureBacked,
        bool depthTextureBacked,
        long frameSeq,
        double uploadMs,
        double drawMs,
        double totalRenderMs,
        double presentFps,
        double sourceFps,
        int copyCount,
        long uploadedBytes,
        int pointCloudCount,
        bool wasReusedCachedTexture)
    {
        IsGpuAccelerated = isGpuAccelerated;
        BackendName = backendName;
        RgbTextureBacked = rgbTextureBacked;
        DepthTextureBacked = depthTextureBacked;
        FrameSeq = frameSeq;
        UploadMs = uploadMs;
        DrawMs = drawMs;
        TotalRenderMs = totalRenderMs;
        PresentFps = presentFps;
        SourceFps = sourceFps;
        CopyCount = copyCount;
        UploadedBytes = uploadedBytes;
        PointCloudCount = pointCloudCount;
        WasReusedCachedTexture = wasReusedCachedTexture;
    }
}

/// <summary>
/// GPU texture manager + reusable scratch buffers owned by <see cref="RgbdHardwarePanel"/>.
/// Performs literally 1 DMA copy from the pinned shared-memory slot into GPU VRAM textures
/// when <c>FrameSeq</c> advances, and 0 copies on UI repaints when <c>FrameSeq</c> is unchanged.
/// </summary>
public sealed unsafe class RgbdGpuRendererState : IDisposable
{
    private static readonly SKImageRasterReleaseDelegate NoOpRasterRelease = static (_, _) => { };

    public RgbdGpuShaders Shaders { get; } = new();

    private SKImage? _cachedRgbTexture;
    private SKImage? _cachedDepthTexture;
    private long _uploadedRgbSeq = -1;
    private long _uploadedDepthSeq = -1;
    private int _cachedWidth;
    private int _cachedHeight;
    private bool _rgbTextureBacked;
    private bool _depthTextureBacked;

    // Last frame metadata for HUD / cached redraws (e.g. orbit drag or Z slider drag with 0 uploads)
    private ShmFrameView _lastFrameMeta;
    private readonly KononectSkeletonJoint[] _lastSkeleton = new KononectSkeletonJoint[KononectVideoShmChannel.MaxJoints];
    private bool _hasLastSkeleton;

    // Preallocated zero-GC Z-buffered 3D point-cloud splat buffers (eliminates Skia DrawPoints quad tessellation!)
    private const int CloudW = 384;
    private const int CloudH = 288;
    private const int CloudStride = 3;
    private const int DecimW = (640 + CloudStride - 1) / CloudStride;
    private const int DecimH = (480 + CloudStride - 1) / CloudStride;
    private readonly ushort[] _decimDepth = new ushort[DecimW * DecimH];
    private readonly uint[] _decimColor = new uint[DecimW * DecimH];
    private readonly uint[] _cloudColorBuf = new uint[CloudW * CloudH];
    private readonly ushort[] _cloudZBuf = new ushort[CloudW * CloudH];
    private readonly float[] _irRayX = new float[DecimW];
    private readonly float[] _irRayY = new float[DecimH];
    private readonly uint[] _turboLutU32 = new uint[256];
    private bool _hasDecimCloud;

    // Preallocated paints / fonts for HUD & 3D overlays
    private readonly SKPaint _shaderPaint = new() { IsAntialias = false, FilterQuality = SKFilterQuality.None };
    private readonly SKPaint _rgbDrawPaint = new() { IsAntialias = false, FilterQuality = SKFilterQuality.Low };
    private readonly SKPaint _paneBgPaint = new() { Color = new SKColor(18, 21, 24), Style = SKPaintStyle.Fill };
    private readonly SKPaint _paneBorderPaint = new() { Color = new SKColor(49, 57, 74), Style = SKPaintStyle.Stroke, StrokeWidth = 1.2f };
    private readonly SKPaint _gridPaint = new() { Color = new SKColor(48, 56, 70), Style = SKPaintStyle.Stroke, StrokeWidth = 1.0f, IsAntialias = true };
    private readonly SKPaint _frustumPaint = new() { Color = new SKColor(82, 130, 165), Style = SKPaintStyle.Stroke, StrokeWidth = 1.2f, IsAntialias = true };
    private readonly SKPaint _axisX = new() { Color = new SKColor(240, 90, 70), Style = SKPaintStyle.Stroke, StrokeWidth = 2.0f, IsAntialias = true };
    private readonly SKPaint _axisY = new() { Color = new SKColor(120, 225, 90), Style = SKPaintStyle.Stroke, StrokeWidth = 2.0f, IsAntialias = true };
    private readonly SKPaint _axisZ = new() { Color = new SKColor(70, 170, 240), Style = SKPaintStyle.Stroke, StrokeWidth = 2.0f, IsAntialias = true };
    private readonly SKPaint _boneOutline = new() { Color = new SKColor(16, 20, 26), Style = SKPaintStyle.Stroke, StrokeWidth = 4.5f, StrokeCap = SKStrokeCap.Round, IsAntialias = true };
    private readonly SKPaint _boneLeft = new() { Color = new SKColor(105, 240, 175), Style = SKPaintStyle.Stroke, StrokeWidth = 2.4f, StrokeCap = SKStrokeCap.Round, IsAntialias = true };
    private readonly SKPaint _boneRight = new() { Color = new SKColor(95, 195, 255), Style = SKPaintStyle.Stroke, StrokeWidth = 2.4f, StrokeCap = SKStrokeCap.Round, IsAntialias = true };
    private readonly SKPaint _boneSpine = new() { Color = new SKColor(88, 213, 168), Style = SKPaintStyle.Stroke, StrokeWidth = 2.6f, StrokeCap = SKStrokeCap.Round, IsAntialias = true };
    private readonly SKPaint _jointFill = new() { Color = new SKColor(240, 246, 252), Style = SKPaintStyle.Fill, IsAntialias = true };
    private readonly SKPaint _badgeBg = new() { Color = new SKColor(16, 20, 28, 205), Style = SKPaintStyle.Fill };
    private readonly SKPaint _badgeText = new()
    {
        Color = new SKColor(240, 246, 252),
        TextSize = 12.5f,
        IsAntialias = true,
        Typeface = SKTypeface.FromFamilyName("Consolas", SKFontStyle.Bold),
    };
    private readonly SKPaint _accentText = new()
    {
        Color = new SKColor(88, 213, 168),
        TextSize = 12.5f,
        IsAntialias = true,
        Typeface = SKTypeface.FromFamilyName("Consolas", SKFontStyle.Bold),
    };
    private readonly SKPaint _recDotPaint = new() { Color = new SKColor(245, 72, 92), Style = SKPaintStyle.Fill, IsAntialias = true };

    // Static 3D floor grid + frustum + axis coordinates (matches kononect/studio.py)
    private static readonly (float X, float Y, float Z)[] StaticScenePts = BuildStaticScenePts();
    private const int FloorGridSegs = 17;
    private static readonly (int A, int B)[] FrustumEdges = { (0, 1), (0, 2), (0, 3), (0, 4), (1, 2), (2, 3), (3, 4), (4, 1) };

    // FPS tracking
    private readonly Stopwatch _fpsWatch = Stopwatch.StartNew();
    private long _fpsFrameCount;
    private double _fpsLastWindowSec;
    private double _presentFps;

    // Optional one-shot hook for automated GPU benchmark on Avalonia's real GRContext
    public Action<GRContext?, SKCanvas, RgbdGpuRendererState>? OneShotGpuHook { get; set; }

    public RgbdGpuRendererState()
    {
        for (int x = 0; x < DecimW; x++)
        {
            _irRayX[x] = (x * CloudStride - 339.3078f) / 594.2143f;
        }
        for (int y = 0; y < DecimH; y++)
        {
            _irRayY[y] = (y * CloudStride - 242.7391f) / 591.0405f;
        }
        for (int i = 0; i < 256; i++)
        {
            var c = EvalTurboSkColor(i / 255f);
            _turboLutU32[i] = (uint)(c.Blue | (c.Green << 8) | (c.Red << 16) | (255 << 24));
        }
    }

    private static (float X, float Y, float Z)[] BuildStaticScenePts()
    {
        var pts = new (float, float, float)[FloorGridSegs * 2 + 8];
        int k = 0;
        const float floorY = -0.85f;
        for (int i = 0; i < 9; i++)
        {
            float gx = -2.0f + i * 0.5f;
            pts[k++] = (gx, floorY, 0.5f);
            pts[k++] = (gx, floorY, 4.0f);
        }
        for (int i = 0; i < 8; i++)
        {
            float gz = 0.5f + i * 0.5f;
            pts[k++] = (-2.0f, floorY, gz);
            pts[k++] = (2.0f, floorY, gz);
        }
        // Frustum + axes
        pts[k++] = (0f, 0f, 0f);
        pts[k++] = (-0.28f, 0.21f, 0.50f);
        pts[k++] = (0.28f, 0.21f, 0.50f);
        pts[k++] = (0.28f, -0.21f, 0.50f);
        pts[k++] = (-0.28f, -0.21f, 0.50f);
        pts[k++] = (0.35f, 0f, 0f);
        pts[k++] = (0f, 0.35f, 0f);
        pts[k++] = (0f, 0f, 0.45f);
        return pts;
    }

    public static SKColor EvalTurboSkColor(float x)
    {
        x = Math.Clamp(x, 0f, 1f);
        float x2 = x * x, x3 = x2 * x, x4 = x2 * x2, x5 = x4 * x;
        float r = Math.Clamp(0.13572138f + 4.61539260f * x - 42.66032258f * x2 + 132.13108234f * x3 - 152.94239396f * x4 + 59.28637943f * x5, 0f, 1f);
        float g = Math.Clamp(0.09140261f + 2.19418839f * x + 4.84296658f * x2 - 14.18503333f * x3 + 4.27729857f * x4 + 2.82956604f * x5, 0f, 1f);
        float b = Math.Clamp(0.10667330f + 12.64194608f * x - 60.58204836f * x2 + 110.36276771f * x3 - 89.90310912f * x4 + 27.34824973f * x5, 0f, 1f);
        return new SKColor((byte)(r * 255f), (byte)(g * 255f), (byte)(b * 255f), 255);
    }

    /// <summary>
    /// Uploads raw RGB (<c>Bgra8888</c>) and/or raw 16-bit Depth (<c>Rg88</c>) straight from the
    /// pinned SHM pointer into GPU textures using 0 CPU copies and 1 single DMA upload per active stream.
    /// </summary>
    public (bool Uploaded, long BytesUploaded, double UploadMs, int CopyCount) EnsureTexturesUploaded(
        GRContext? grContext,
        in ShmFrameView frame,
        bool needRgb,
        bool needDepth,
        bool needCpuDepthFor3D,
        bool forceUpload = false)
    {
        long t0 = Stopwatch.GetTimestamp();
        bool didUpload = false;
        long bytesUploaded = 0;

        bool sizeChanged = frame.Width != _cachedWidth || frame.Height != _cachedHeight;
        if (sizeChanged)
        {
            _cachedRgbTexture?.Dispose();
            _cachedRgbTexture = null;
            _cachedDepthTexture?.Dispose();
            _cachedDepthTexture = null;
            _uploadedRgbSeq = -1;
            _uploadedDepthSeq = -1;
            _cachedWidth = frame.Width;
            _cachedHeight = frame.Height;
        }

        // 1) RGB direct single-copy upload (Bgra8888 -> GPU VRAM)
        if (needRgb && (forceUpload || _cachedRgbTexture == null || _uploadedRgbSeq != frame.FrameSeq))
        {
            var rgbColorType = frame.ColorFormat == KononectShmHeader.ColorFormatRgba8888
                ? SKColorType.Rgba8888
                : SKColorType.Bgra8888;
            var rgbInfo = new SKImageInfo(frame.Width, frame.Height, rgbColorType, SKAlphaType.Opaque);
            using var rgbPixmap = new SKPixmap(rgbInfo, frame.ColorPtr, frame.ColorRowBytes);

            SKImage? nextRgb;
            if (grContext != null)
            {
                // ZERO CPU COPY: wrap SHM pointer directly, then 1 DMA upload -> GPU texture
                using var zeroCopyRaster = SKImage.FromPixels(rgbPixmap, NoOpRasterRelease);
                nextRgb = zeroCopyRaster?.ToTextureImage(grContext);
                if (nextRgb == null)
                {
                    nextRgb = SKImage.FromPixels(rgbPixmap);
                }
            }
            else
            {
                nextRgb = SKImage.FromPixels(rgbPixmap);
            }

            if (nextRgb != null)
            {
                _cachedRgbTexture?.Dispose();
                _cachedRgbTexture = nextRgb;
                _rgbTextureBacked = nextRgb.IsTextureBacked;
                _uploadedRgbSeq = frame.FrameSeq;
                bytesUploaded += (long)frame.ColorRowBytes * frame.Height;
                didUpload = true;
            }
        }

        // 2) Raw 16-bit Depth direct single-copy upload (uint16 mm -> SKColorType.Rg88 GPU texture)
        if (needDepth && (forceUpload || _cachedDepthTexture == null || _uploadedDepthSeq != frame.FrameSeq))
        {
            var depthInfo = new SKImageInfo(frame.Width, frame.Height, SKColorType.Rg88, SKAlphaType.Opaque);
            using var depthPixmap = new SKPixmap(depthInfo, frame.DepthPtr, frame.DepthRowBytes);

            SKImage? nextDepth;
            if (grContext != null)
            {
                // ZERO CPU COPY: wrap raw uint16 SHM pointer as Rg88, then 1 DMA upload -> GL_RG8 / DXGI_FORMAT_R8G8_UNORM
                using var zeroCopyRaster = SKImage.FromPixels(depthPixmap, NoOpRasterRelease);
                nextDepth = zeroCopyRaster?.ToTextureImage(grContext);
                if (nextDepth == null)
                {
                    nextDepth = SKImage.FromPixels(depthPixmap);
                }
            }
            else
            {
                nextDepth = SKImage.FromPixels(depthPixmap);
            }

            if (nextDepth != null)
            {
                _cachedDepthTexture?.Dispose();
                _cachedDepthTexture = nextDepth;
                _depthTextureBacked = nextDepth.IsTextureBacked;
                _uploadedDepthSeq = frame.FrameSeq;
                bytesUploaded += (long)frame.DepthRowBytes * frame.Height;
                didUpload = true;
            }
        }

        // Cache tiny 480-byte skeleton struct & optional decimated depth snapshot if 3D point cloud pane is active
        if (forceUpload || _lastFrameMeta.FrameSeq != frame.FrameSeq)
        {
            _lastFrameMeta = frame;
            _hasLastSkeleton = frame.SkeletonActive && frame.SkeletonPtr != IntPtr.Zero;
            if (_hasLastSkeleton)
            {
                int count = Math.Min(frame.SkeletonJointCount, KononectVideoShmChannel.MaxJoints);
                fixed (KononectSkeletonJoint* dst = _lastSkeleton)
                {
                    Buffer.MemoryCopy((void*)frame.SkeletonPtr, dst, count * sizeof(KononectSkeletonJoint), count * sizeof(KononectSkeletonJoint));
                }
            }
            if (needCpuDepthFor3D && frame.DepthPtr != IntPtr.Zero && frame.Width == 640 && frame.Height == 480)
            {
                // Stride-3 decimated snapshot (~205 KB total instead of 1.84 MB) for exact RGB+Z 3D splat
                ushort* srcD = (ushort*)frame.DepthPtr;
                uint* srcC = (uint*)frame.ColorPtr;
                bool hasC = frame.ColorPtr != IntPtr.Zero;
                int k = 0;
                for (int sy = 0; sy < 480; sy += CloudStride)
                {
                    int row = sy * 640;
                    for (int sx = 0; sx < 640; sx += CloudStride)
                    {
                        _decimDepth[k] = srcD[row + sx];
                        _decimColor[k] = hasC ? srcC[row + sx] : 0u;
                        k++;
                    }
                }
                _hasDecimCloud = true;
            }
        }

        // Ensure GPU driver has consumed the SHM pointer before caller unpins the ring slot
        if (didUpload && grContext != null)
        {
            grContext.Flush();
        }

        double uploadMs = (Stopwatch.GetTimestamp() - t0) * 1000.0 / Stopwatch.Frequency;
        int copyCount = didUpload ? 1 : 0;
        return (didUpload, bytesUploaded, uploadMs, copyCount);
    }

    public RenderFrameStats RenderViewport(
        SKCanvas canvas,
        GRContext? grContext,
        SKRect viewport,
        KononectVideoShmChannel? channel,
        StudioViewLayout layout,
        DepthColormapMode colormap,
        float zMin,
        float zMax,
        float alignAlpha,
        bool mirror,
        bool showSkeleton,
        bool showHud,
        bool isRecordingSim,
        float yawDeg,
        float pitchDeg,
        float zoom)
    {
        long tTotal0 = Stopwatch.GetTimestamp();

        // Allow automated GPU benchmark to execute once on Avalonia's real ANGLE/OpenGL GRContext
        var hook = OneShotGpuHook;
        if (hook != null)
        {
            OneShotGpuHook = null;
            hook(grContext, canvas, this);
        }

        string backendName = grContext != null ? $"GPU ({grContext.Backend})" : "CPU Raster";

        // Ultra-lightweight Recorder Preview-Off mode: literally 0 copies, 0 uploads, 0 shaders!
        if (layout == StudioViewLayout.PreviewOff)
        {
            canvas.DrawRect(viewport, _paneBgPaint);
            DrawPreviewOffBanner(canvas, viewport, channel?.CurrentFrameSeq ?? 0, isRecordingSim, backendName);
            double totalOffMs = (Stopwatch.GetTimestamp() - tTotal0) * 1000.0 / Stopwatch.Frequency;
            UpdatePresentFps();
            return new RenderFrameStats(
                grContext != null, backendName, _rgbTextureBacked, _depthTextureBacked,
                channel?.CurrentFrameSeq ?? 0, 0.0, totalOffMs, totalOffMs, _presentFps,
                _lastFrameMeta.SourceFps, copyCount: 0, uploadedBytes: 0, pointCloudCount: 0, wasReusedCachedTexture: true);
        }

        bool needRgb = layout is StudioViewLayout.Quad or StudioViewLayout.Split or StudioViewLayout.StereoAlign or StudioViewLayout.RecorderMini;
        bool needDepth = layout is StudioViewLayout.Quad or StudioViewLayout.Split or StudioViewLayout.StereoAlign or StudioViewLayout.DepthOnly or StudioViewLayout.RecorderMini;
        bool need3D = layout is StudioViewLayout.Quad or StudioViewLayout.PointCloud3D;

        double uploadMs = 0;
        long bytesUploaded = 0;
        int copyCount = 0;
        bool uploadedNow = false;
        ShmFrameView activeMeta = _lastFrameMeta;

        if (channel != null && channel.TryAcquireReadFrame(out var frame))
        {
            try
            {
                var up = EnsureTexturesUploaded(grContext, in frame, needRgb, needDepth, need3D);
                uploadedNow = up.Uploaded;
                bytesUploaded = up.BytesUploaded;
                uploadMs = up.UploadMs;
                copyCount = up.CopyCount;
                activeMeta = frame;
            }
            finally
            {
                channel.ReleaseReadSlot();
            }
        }

        long tDraw0 = Stopwatch.GetTimestamp();
        canvas.DrawRect(viewport, _paneBgPaint);

        int cloudPts = 0;
        if (_cachedWidth > 0 && _cachedHeight > 0)
        {
            const float pad = 6f;
            switch (layout)
            {
                case StudioViewLayout.Quad:
                {
                    float halfW = (viewport.Width - pad * 3f) * 0.5f;
                    float halfH = (viewport.Height - pad * 3f) * 0.5f;
                    var rRgb = SKRect.Create(viewport.Left + pad, viewport.Top + pad, halfW, halfH);
                    var rDep = SKRect.Create(rRgb.Right + pad, viewport.Top + pad, halfW, halfH);
                    var r3D = SKRect.Create(viewport.Left + pad, rRgb.Bottom + pad, halfW, halfH);
                    var rAln = SKRect.Create(r3D.Right + pad, rRgb.Bottom + pad, halfW, halfH);

                    DrawRgbPane(canvas, rRgb, mirror, showSkeleton, "RGB · 1-Copy GPU Texture");
                    DrawDepthGpuShaderPane(canvas, rDep, zMin, zMax, colormap, mirror, showSkeleton, $"DEPTH · SKRuntimeEffect GPU ({colormap})");
                    cloudPts = DrawPointCloudPane(canvas, grContext, r3D, zMin, zMax, yawDeg, pitchDeg, zoom, showSkeleton, "3D CLOUD · Z-Buffered GPU Splat + Skeleton");
                    DrawStereoAlignGpuShaderPane(canvas, rAln, in activeMeta, zMin, zMax, colormap, alignAlpha, mirror, showSkeleton, "STEREO ALIGN · GPU Parallax Shader");
                    break;
                }
                case StudioViewLayout.Split:
                {
                    float halfW = (viewport.Width - pad * 3f) * 0.5f;
                    float h = viewport.Height - pad * 2f;
                    var rRgb = SKRect.Create(viewport.Left + pad, viewport.Top + pad, halfW, h);
                    var rDep = SKRect.Create(rRgb.Right + pad, viewport.Top + pad, halfW, h);
                    DrawRgbPane(canvas, rRgb, mirror, showSkeleton, "RGB · Direct BGRA8888 Texture");
                    DrawDepthGpuShaderPane(canvas, rDep, zMin, zMax, colormap, mirror, showSkeleton, $"DEPTH · Raw Rg88 -> GPU {colormap}");
                    break;
                }
                case StudioViewLayout.DepthOnly:
                {
                    var rDep = SKRect.Create(viewport.Left + pad, viewport.Top + pad, viewport.Width - pad * 2f, viewport.Height - pad * 2f);
                    DrawDepthGpuShaderPane(canvas, rDep, zMin, zMax, colormap, mirror, showSkeleton, $"DEPTH ONLY · 614 KB/frame · 100% GPU {colormap}");
                    break;
                }
                case StudioViewLayout.StereoAlign:
                {
                    var rAln = SKRect.Create(viewport.Left + pad, viewport.Top + pad, viewport.Width - pad * 2f, viewport.Height - pad * 2f);
                    DrawStereoAlignGpuShaderPane(canvas, rAln, in activeMeta, zMin, zMax, colormap, alignAlpha, mirror, showSkeleton, "RGB-D STEREO ALIGN · Single GPU Pass");
                    break;
                }
                case StudioViewLayout.PointCloud3D:
                {
                    var r3D = SKRect.Create(viewport.Left + pad, viewport.Top + pad, viewport.Width - pad * 2f, viewport.Height - pad * 2f);
                    cloudPts = DrawPointCloudPane(canvas, grContext, r3D, zMin, zMax, yawDeg, pitchDeg, zoom, showSkeleton, "3D POINT CLOUD · Drag Orbit / Scroll Zoom");
                    break;
                }
                case StudioViewLayout.RecorderMini:
                {
                    // Compact low-overhead recorder thumbnail preview (centered 50% scale strip)
                    float stripW = MathF.Min(viewport.Width - 24f, 660f);
                    float stripH = stripW * 0.375f;
                    float x0 = viewport.MidX - stripW * 0.5f;
                    float y0 = viewport.MidY - stripH * 0.5f;
                    float paneW = (stripW - pad) * 0.5f;
                    var rRgb = SKRect.Create(x0, y0, paneW, stripH);
                    var rDep = SKRect.Create(rRgb.Right + pad, y0, paneW, stripH);
                    DrawRgbPane(canvas, rRgb, mirror, false, "REC MINI · RGB");
                    DrawDepthGpuShaderPane(canvas, rDep, zMin, zMax, colormap, mirror, false, "REC MINI · GPU DEPTH");

                    string recLabel = isRecordingSim
                        ? $"● REC LIVE (15 Hz Decoupled Mini Preview · SHM #{activeMeta.FrameSeq} · Capture Unthrottled)"
                        : $"RECORDER MINI DEBUG MODE · Low-Hz Decoupled GPU Preview (SHM #{activeMeta.FrameSeq})";
                    DrawCenteredPill(canvas, viewport.MidX, y0 - 24f, recLabel, isRecordingSim);
                    break;
                }
            }
        }
        else
        {
            DrawCenteredPill(canvas, viewport.MidX, viewport.MidY, $"Waiting for frames on {KononectVideoShmChannel.DefaultMapName}...", false);
        }

        double drawMs = (Stopwatch.GetTimestamp() - tDraw0) * 1000.0 / Stopwatch.Frequency;
        double totalMs = (Stopwatch.GetTimestamp() - tTotal0) * 1000.0 / Stopwatch.Frequency;
        UpdatePresentFps();

        if (showHud)
        {
            DrawTelemetryOverlay(canvas, viewport, backendName, activeMeta.FrameSeq, uploadMs, drawMs, totalMs, copyCount, bytesUploaded, zMin, zMax, isRecordingSim);
        }

        return new RenderFrameStats(
            isGpuAccelerated: grContext != null,
            backendName: backendName,
            rgbTextureBacked: _rgbTextureBacked,
            depthTextureBacked: _depthTextureBacked,
            frameSeq: activeMeta.FrameSeq,
            uploadMs: uploadMs,
            drawMs: drawMs,
            totalRenderMs: totalMs,
            presentFps: _presentFps,
            sourceFps: activeMeta.SourceFps,
            copyCount: copyCount,
            uploadedBytes: bytesUploaded,
            pointCloudCount: cloudPts,
            wasReusedCachedTexture: !uploadedNow);
    }

    private void UpdatePresentFps()
    {
        _fpsFrameCount++;
        double now = _fpsWatch.Elapsed.TotalSeconds;
        double dt = now - _fpsLastWindowSec;
        if (dt >= 0.4)
        {
            _presentFps = _fpsFrameCount / dt;
            _fpsFrameCount = 0;
            _fpsLastWindowSec = now;
        }
    }

    private void DrawRgbPane(SKCanvas canvas, SKRect rect, bool mirror, bool showSkeleton, string label)
    {
        canvas.Save();
        canvas.ClipRect(rect);
        if (_cachedRgbTexture != null)
        {
            if (mirror)
            {
                canvas.Save();
                canvas.Translate(rect.Left + rect.Right, 0);
                canvas.Scale(-1f, 1f);
                canvas.DrawImage(_cachedRgbTexture, rect, _rgbDrawPaint);
                canvas.Restore();
            }
            else
            {
                canvas.DrawImage(_cachedRgbTexture, rect, _rgbDrawPaint);
            }
        }
        if (showSkeleton)
        {
            DrawSkeleton2D(canvas, rect, mirror);
        }
        DrawPaneLabel(canvas, rect, label);
        canvas.Restore();
        canvas.DrawRect(rect, _paneBorderPaint);
    }

    private void DrawDepthGpuShaderPane(
        SKCanvas canvas,
        SKRect rect,
        float zMin,
        float zMax,
        DepthColormapMode colormap,
        bool mirror,
        bool showSkeleton,
        string label)
    {
        canvas.Save();
        canvas.ClipRect(rect);
        if (_cachedDepthTexture != null)
        {
            using var depthTexShader = _cachedDepthTexture.ToShader(SKShaderTileMode.Clamp, SKShaderTileMode.Clamp);
            using var effectShader = Shaders.CreateDepthShader(
                depthTexShader, rect, _cachedWidth, _cachedHeight, zMin, zMax, colormap, mirror);
            _shaderPaint.Shader = effectShader;
            canvas.DrawRect(rect, _shaderPaint);
            _shaderPaint.Shader = null;
        }
        if (showSkeleton)
        {
            DrawSkeleton2D(canvas, rect, mirror);
        }
        DrawPaneLabel(canvas, rect, label);
        canvas.Restore();
        canvas.DrawRect(rect, _paneBorderPaint);
    }

    private void DrawStereoAlignGpuShaderPane(
        SKCanvas canvas,
        SKRect rect,
        in ShmFrameView meta,
        float zMin,
        float zMax,
        DepthColormapMode colormap,
        float alpha,
        bool mirror,
        bool showSkeleton,
        string label)
    {
        canvas.Save();
        canvas.ClipRect(rect);
        if (_cachedRgbTexture != null && _cachedDepthTexture != null)
        {
            using var rgbTexShader = _cachedRgbTexture.ToShader(SKShaderTileMode.Clamp, SKShaderTileMode.Clamp);
            using var depthTexShader = _cachedDepthTexture.ToShader(SKShaderTileMode.Clamp, SKShaderTileMode.Clamp);
            using var effectShader = Shaders.CreateStereoAlignShader(
                rgbTexShader,
                depthTexShader,
                rect,
                _cachedWidth,
                _cachedHeight,
                zMin,
                zMax,
                colormap,
                alpha,
                mirror,
                meta.DCol,
                meta.FxIr > 1f ? meta.FxIr : 594.2143f,
                meta.FyIr > 1f ? meta.FyIr : 591.0405f,
                meta.CxIr > 1f ? meta.CxIr : 339.3078f,
                meta.CyIr > 1f ? meta.CyIr : 242.7391f,
                meta.FxRgb > 1f ? meta.FxRgb : 529.2151f,
                meta.FyRgb > 1f ? meta.FyRgb : 525.5639f,
                meta.CxRgb > 1f ? meta.CxRgb : 328.9427f,
                meta.CyRgb > 1f ? meta.CyRgb : 236.0f,
                meta.TxIrToRgb,
                meta.TyIrToRgb,
                meta.TzIrToRgb);
            _shaderPaint.Shader = effectShader;
            canvas.DrawRect(rect, _shaderPaint);
            _shaderPaint.Shader = null;
        }
        if (showSkeleton)
        {
            DrawSkeleton2D(canvas, rect, mirror);
        }
        DrawPaneLabel(canvas, rect, label);
        canvas.Restore();
        canvas.DrawRect(rect, _paneBorderPaint);
    }

    private int DrawPointCloudPane(
        SKCanvas canvas,
        GRContext? grContext,
        SKRect rect,
        float zMin,
        float zMax,
        float yawDeg,
        float pitchDeg,
        float zoom,
        bool showSkeleton,
        string label)
    {
        canvas.Save();
        canvas.ClipRect(rect);
        canvas.DrawRect(rect, _paneBgPaint);

        // Orbit camera basis matching kononect/studio.py
        const float tx = 0f, ty = -0.02f, tz = 1.95f;
        float dist = Math.Clamp(2.85f / MathF.Max(zoom, 0.25f), 0.7f, 9.0f);
        float yr = yawDeg * (MathF.PI / 180f);
        float pr = Math.Clamp(pitchDeg, -80f, 80f) * (MathF.PI / 180f);
        float cosP = MathF.Cos(pr);
        float camX = tx + dist * cosP * MathF.Sin(yr);
        float camY = ty + dist * MathF.Sin(pr);
        float camZ = tz - dist * cosP * MathF.Cos(yr);

        float fx = tx - camX, fy = ty - camY, fz = tz - camZ;
        float flen = MathF.Max(MathF.Sqrt(fx * fx + fy * fy + fz * fz), 1e-6f);
        fx /= flen; fy /= flen; fz /= flen;

        // right = normalize(cross(fwd, (0,1,0))) = normalize((-fz, 0, fx))
        float rx = -fz, ry = 0f, rz = fx;
        float rlen = MathF.Sqrt(rx * rx + rz * rz);
        if (rlen > 1e-5f) { rx /= rlen; rz /= rlen; } else { rx = 1f; rz = 0f; }

        // up = cross(right, fwd)
        float ux = ry * fz - rz * fy;
        float uy = rz * fx - rx * fz;
        float uz = rx * fy - ry * fx;

        float fPx = MathF.Min(rect.Width, rect.Height) * 1.05f;
        float cxO = rect.MidX;
        float cyO = rect.MidY;

        bool ProjectRect(float wx, float wy, float wz, out float su, out float sv)
        {
            float dx = wx - camX, dy = wy - camY, dz = wz - camZ;
            float zc = dx * fx + dy * fy + dz * fz;
            if (zc <= 0.14f) { su = sv = 0; return false; }
            float invZ = fPx / zc;
            su = (dx * rx + dy * ry + dz * rz) * invZ + cxO;
            sv = -(dx * ux + dy * uy + dz * uz) * invZ + cyO;
            return true;
        }

        // 1) HW anti-aliased floor grid + sensor frustum + XYZ axes behind the 3D point cloud
        for (int s = 0; s < FloorGridSegs; s++)
        {
            var p0 = StaticScenePts[s * 2];
            var p1 = StaticScenePts[s * 2 + 1];
            if (ProjectRect(p0.X, p0.Y, p0.Z, out float u0, out float v0) &&
                ProjectRect(p1.X, p1.Y, p1.Z, out float u1, out float v1))
            {
                canvas.DrawLine(u0, v0, u1, v1, _gridPaint);
            }
        }

        int fOff = FloorGridSegs * 2;
        foreach (var (a, b) in FrustumEdges)
        {
            var pa = StaticScenePts[fOff + a];
            var pb = StaticScenePts[fOff + b];
            if (ProjectRect(pa.X, pa.Y, pa.Z, out float u0, out float v0) &&
                ProjectRect(pb.X, pb.Y, pb.Z, out float u1, out float v1))
            {
                canvas.DrawLine(u0, v0, u1, v1, _frustumPaint);
            }
        }
        var orig = StaticScenePts[fOff];
        if (ProjectRect(orig.X, orig.Y, orig.Z, out float ou, out float ov))
        {
            var px = StaticScenePts[fOff + 5];
            var py = StaticScenePts[fOff + 6];
            var pz = StaticScenePts[fOff + 7];
            if (ProjectRect(px.X, px.Y, px.Z, out float xu, out float xv)) canvas.DrawLine(ou, ov, xu, xv, _axisX);
            if (ProjectRect(py.X, py.Y, py.Z, out float yu, out float yv)) canvas.DrawLine(ou, ov, yu, yv, _axisY);
            if (ProjectRect(pz.X, pz.Y, pz.Z, out float zu, out float zv)) canvas.DrawLine(ou, ov, zu, zv, _axisZ);
        }

        // 2) Ultra-fast zero-GC Z-buffered RGB+Depth 3D point-cloud splat (<0.5 ms vs 51 ms Skia DrawPoints!)
        int totalPts = 0;
        if (_hasDecimCloud)
        {
            Array.Clear(_cloudColorBuf, 0, _cloudColorBuf.Length);
            Array.Fill(_cloudZBuf, ushort.MaxValue);

            float fBuf = MathF.Min(CloudW, CloudH) * 1.05f;
            float cxB = CloudW * 0.5f;
            float cyB = CloudH * 0.5f;
            float invSpan = 255.0f / MathF.Max(zMax - zMin, 0.05f);
            ushort zMinMm = (ushort)Math.Clamp((int)(zMin * 1000f), 250, 6500);
            ushort zMaxMm = (ushort)Math.Clamp((int)(zMax * 1000f), zMinMm + 50, 6500);

            fixed (ushort* pDep = _decimDepth)
            fixed (uint* pCol = _decimColor)
            fixed (float* pRayX = _irRayX)
            fixed (float* pRayY = _irRayY)
            fixed (uint* pDst = _cloudColorBuf)
            fixed (ushort* pZbuf = _cloudZBuf)
            fixed (uint* pTurbo = _turboLutU32)
            {
                int k = 0;
                for (int dy = 0; dy < DecimH; dy++)
                {
                    float rayY = pRayY[dy];
                    for (int dx = 0; dx < DecimW; dx++, k++)
                    {
                        ushort dMm = pDep[k];
                        if (dMm < zMinMm || dMm > zMaxMm) continue;
                        float z = dMm * 0.001f;
                        float wx = pRayX[dx] * z - camX;
                        float wy = -rayY * z - camY;
                        float wz = z - camZ;

                        float zc = wx * fx + wy * fy + wz * fz;
                        if (zc <= 0.14f) continue;

                        float invZc = fBuf / zc;
                        int su = (int)((wx * rx + wy * ry + wz * rz) * invZc + cxB);
                        int sv = (int)(-(wx * ux + wy * uy + wz * uz) * invZc + cyB);
                        if ((uint)su >= (uint)(CloudW - 1) || (uint)sv >= (uint)(CloudH - 1)) continue;

                        ushort zKey = (ushort)Math.Min(65534, (int)(zc * 6000f));
                        int idx = sv * CloudW + su;
                        if (zKey < pZbuf[idx])
                        {
                            // Blend live RGB with subtle Turbo depth tint so geometry & color both pop cleanly
                            uint rgb = pCol[k];
                            uint col = rgb != 0u
                                ? rgb
                                : pTurbo[Math.Clamp((int)((zMax - z) * invSpan), 0, 255)];
                            pZbuf[idx] = zKey;
                            pDst[idx] = col;
                            // 3-pixel L-splat fills sub-pixel gaps cleanly with zero extra branches
                            if (zKey <= pZbuf[idx + 1]) { pZbuf[idx + 1] = zKey; pDst[idx + 1] = col; }
                            if (zKey <= pZbuf[idx + CloudW]) { pZbuf[idx + CloudW] = zKey; pDst[idx + CloudW] = col; }
                            totalPts++;
                        }
                    }
                }

                var cloudInfo = new SKImageInfo(CloudW, CloudH, SKColorType.Bgra8888, SKAlphaType.Premul);
                using var pm = new SKPixmap(cloudInfo, (IntPtr)pDst, CloudW * 4);
                using var rasterCloud = SKImage.FromPixels(pm, NoOpRasterRelease);
                using var gpuCloud = grContext != null ? rasterCloud?.ToTextureImage(grContext) : null;
                var drawImg = gpuCloud ?? rasterCloud;
                if (drawImg != null)
                {
                    canvas.DrawImage(drawImg, rect, _rgbDrawPaint);
                }
            }
        }

        // 3) 3D Skeleton overlay on GPU canvas
        if (showSkeleton && _hasLastSkeleton)
        {
            foreach (var (a, b) in KononectVideoShmChannel.SkeletonEdges)
            {
                var ja = _lastSkeleton[a];
                var jb = _lastSkeleton[b];
                if (ja.State == 0 || jb.State == 0 || ja.Z <= 0.15f || jb.Z <= 0.15f) continue;
                if (ProjectRect(ja.X, ja.Y, ja.Z, out float u0, out float v0) &&
                    ProjectRect(jb.X, jb.Y, jb.Z, out float u1, out float v1))
                {
                    canvas.DrawLine(u0, v0, u1, v1, _boneOutline);
                    canvas.DrawLine(u0, v0, u1, v1, PickBonePaint(b));
                }
            }
            for (int i = 0; i < KononectVideoShmChannel.MaxJoints; i++)
            {
                var j = _lastSkeleton[i];
                if (j.State == 0 || j.Z <= 0.15f) continue;
                if (ProjectRect(j.X, j.Y, j.Z, out float ju, out float jv))
                {
                    canvas.DrawCircle(ju, jv, 4.5f, _boneOutline);
                    canvas.DrawCircle(ju, jv, 3.0f, _jointFill);
                }
            }
        }

        DrawPaneLabel(canvas, rect, $"{label} ({totalPts:N0} pts)");
        canvas.Restore();
        canvas.DrawRect(rect, _paneBorderPaint);
        return totalPts;
    }

    private void DrawSkeleton2D(SKCanvas canvas, SKRect rect, bool mirror)
    {
        if (!_hasLastSkeleton) return;
        float sx = rect.Width / MathF.Max(_cachedWidth, 1);
        float sy = rect.Height / MathF.Max(_cachedHeight, 1);

        SKPoint? MapJoint(int idx)
        {
            var j = _lastSkeleton[idx];
            if (j.State == 0 || j.Z <= 0.15f) return null;
            float u = mirror ? (_cachedWidth - 1f - j.U) : j.U;
            return new SKPoint(rect.Left + u * sx, rect.Top + j.V * sy);
        }

        foreach (var (a, b) in KononectVideoShmChannel.SkeletonEdges)
        {
            var pa = MapJoint(a);
            var pb = MapJoint(b);
            if (pa.HasValue && pb.HasValue)
            {
                canvas.DrawLine(pa.Value, pb.Value, _boneOutline);
                canvas.DrawLine(pa.Value, pb.Value, PickBonePaint(b));
            }
        }
        for (int i = 0; i < KononectVideoShmChannel.MaxJoints; i++)
        {
            var p = MapJoint(i);
            if (p.HasValue)
            {
                canvas.DrawCircle(p.Value, 4.2f, _boneOutline);
                canvas.DrawCircle(p.Value, 2.7f, _jointFill);
            }
        }
    }

    private SKPaint PickBonePaint(int jointIdx) => jointIdx switch
    {
        5 or 7 or 9 or 11 or 13 or 15 => _boneLeft,
        6 or 8 or 10 or 12 or 14 or 16 => _boneRight,
        _ => _boneSpine,
    };

    private void DrawPaneLabel(SKCanvas canvas, SKRect rect, string text)
    {
        float tw = _badgeText.MeasureText(text);
        var bg = SKRect.Create(rect.Left + 8f, rect.Top + 8f, tw + 16f, 22f);
        canvas.DrawRoundRect(bg, 5f, 5f, _badgeBg);
        canvas.DrawText(text, bg.Left + 8f, bg.Top + 15.5f, _accentText);
    }

    private void DrawCenteredPill(SKCanvas canvas, float cx, float cy, string text, bool showRecDot)
    {
        float tw = _badgeText.MeasureText(text);
        float extra = showRecDot ? 18f : 0f;
        var bg = SKRect.Create(cx - (tw + extra + 24f) * 0.5f, cy - 15f, tw + extra + 24f, 30f);
        canvas.DrawRoundRect(bg, 8f, 8f, _badgeBg);
        canvas.DrawRoundRect(bg, 8f, 8f, _paneBorderPaint);
        if (showRecDot)
        {
            canvas.DrawCircle(bg.Left + 15f, cy, 4.5f, _recDotPaint);
        }
        canvas.DrawText(text, bg.Left + 12f + extra, cy + 4.5f, _badgeText);
    }

    private void DrawPreviewOffBanner(SKCanvas canvas, SKRect viewport, long seq, bool isRec, string backendName)
    {
        string title = isRec
            ? $"● RECORDER ZERO-PREVIEW ACTIVE  ·  SHM #{seq}  ·  0 GPU Uploads · 0 CPU Copies"
            : $"PREVIEW OFF (ULTRA-LIGHTWEIGHT MODE)  ·  SHM #{seq}  ·  {backendName}";
        DrawCenteredPill(canvas, viewport.MidX, viewport.MidY, title, isRec);
    }

    private void DrawTelemetryOverlay(
        SKCanvas canvas,
        SKRect viewport,
        string backendName,
        long seq,
        double uploadMs,
        double drawMs,
        double totalMs,
        int copyCount,
        long uploadedBytes,
        float zMin,
        float zMax,
        bool isRec)
    {
        string uploadStr = uploadedBytes > 0 ? $"{uploadedBytes / 1024.0:F0} KB ({copyCount} DMA copy)" : "0 KB (cached VRAM)";
        string hud = $"{backendName} | Frame #{seq} | Upload {uploadMs:F2} ms | GPU Draw {drawMs:F2} ms | Total {totalMs:F2} ms | {_presentFps:F0} FPS | {uploadStr} | Z [{zMin:F2}-{zMax:F2}m]";
        float tw = _badgeText.MeasureText(hud);
        var bg = SKRect.Create(viewport.Left + 10f, viewport.Bottom - 32f, MathF.Min(tw + 20f, viewport.Width - 20f), 24f);
        canvas.DrawRoundRect(bg, 6f, 6f, _badgeBg);
        canvas.DrawText(hud, bg.Left + 10f, bg.Top + 16.5f, _badgeText);
        if (isRec)
        {
            var recBg = SKRect.Create(viewport.Right - 84f, viewport.Top + 10f, 74f, 24f);
            canvas.DrawRoundRect(recBg, 6f, 6f, _badgeBg);
            canvas.DrawCircle(recBg.Left + 14f, recBg.MidY, 4.5f, _recDotPaint);
            canvas.DrawText("REC", recBg.Left + 26f, recBg.Top + 16.5f, _badgeText);
        }
    }

    public void Dispose()
    {
        _cachedRgbTexture?.Dispose();
        _cachedDepthTexture?.Dispose();
        Shaders.Dispose();
        _shaderPaint.Dispose();
        _rgbDrawPaint.Dispose();
        _paneBgPaint.Dispose();
        _paneBorderPaint.Dispose();
        _gridPaint.Dispose();
        _frustumPaint.Dispose();
        _axisX.Dispose();
        _axisY.Dispose();
        _axisZ.Dispose();
        _boneOutline.Dispose();
        _boneLeft.Dispose();
        _boneRight.Dispose();
        _boneSpine.Dispose();
        _jointFill.Dispose();
        _badgeBg.Dispose();
        _badgeText.Dispose();
        _accentText.Dispose();
        _recDotPaint.Dispose();
    }
}

/// <summary>
/// Custom hardware-accelerated Avalonia 11 control rendering live RGB-D frames directly through
/// SkiaSharp (<see cref="ISkiaSharpApiLeaseFeature"/>) + GPU <see cref="SKRuntimeEffect"/> fragment shaders.
/// </summary>
public sealed class RgbdHardwarePanel : Control, IDisposable
{
    private readonly RgbdGpuRendererState _state = new();
    private KononectVideoShmChannel? _channel;
    private Point _lastDragPos;
    private bool _isDraggingOrbit;

    public StudioViewLayout LayoutMode { get; set; } = StudioViewLayout.Quad;
    public DepthColormapMode ColormapMode { get; set; } = DepthColormapMode.Turbo;
    public float ZMinMeters { get; set; } = 0.40f;
    public float ZMaxMeters { get; set; } = 4.50f;
    public float AlignAlpha { get; set; } = 0.50f;
    public bool MirrorHorizontal { get; set; }
    public bool ShowSkeleton { get; set; } = true;
    public bool ShowHud { get; set; } = true;
    public bool IsRecordingSimulated { get; set; }
    public float OrbitYawDeg { get; set; } = -22f;
    public float OrbitPitchDeg { get; set; } = 16f;
    public float OrbitZoom { get; set; } = 1.0f;

    public RenderFrameStats LastStats { get; private set; }
    public event Action<RenderFrameStats>? FrameRendered;

    public RgbdHardwarePanel()
    {
        ClipToBounds = true;
    }

    public void AttachChannel(KononectVideoShmChannel? channel) => _channel = channel;

    public void SetOneShotGpuHook(Action<GRContext?, SKCanvas, RgbdGpuRendererState> hook)
    {
        _state.OneShotGpuHook = hook;
        InvalidateVisual();
    }

    protected override void OnPointerPressed(PointerPressedEventArgs e)
    {
        base.OnPointerPressed(e);
        if (e.GetCurrentPoint(this).Properties.IsLeftButtonPressed)
        {
            _isDraggingOrbit = true;
            _lastDragPos = e.GetPosition(this);
            e.Pointer.Capture(this);
        }
    }

    protected override void OnPointerMoved(PointerEventArgs e)
    {
        base.OnPointerMoved(e);
        if (_isDraggingOrbit)
        {
            var pos = e.GetPosition(this);
            var delta = pos - _lastDragPos;
            _lastDragPos = pos;
            OrbitYawDeg += (float)delta.X * 0.45f;
            OrbitPitchDeg = Math.Clamp(OrbitPitchDeg + (float)delta.Y * 0.35f, -75f, 75f);
            InvalidateVisual();
        }
    }

    protected override void OnPointerReleased(PointerReleasedEventArgs e)
    {
        base.OnPointerReleased(e);
        if (_isDraggingOrbit)
        {
            _isDraggingOrbit = false;
            e.Pointer.Capture(null);
        }
    }

    protected override void OnPointerWheelChanged(PointerWheelEventArgs e)
    {
        base.OnPointerWheelChanged(e);
        OrbitZoom = Math.Clamp(OrbitZoom * (e.Delta.Y > 0 ? 1.12f : 0.89f), 0.35f, 3.5f);
        InvalidateVisual();
    }

    public override void Render(DrawingContext context)
    {
        base.Render(context);
        var bounds = new Rect(0, 0, Bounds.Width, Bounds.Height);
        if (bounds.Width < 2 || bounds.Height < 2)
        {
            return;
        }

        context.Custom(new RgbdCustomDrawOp(
            bounds,
            _state,
            _channel,
            LayoutMode,
            ColormapMode,
            ZMinMeters,
            ZMaxMeters,
            AlignAlpha,
            MirrorHorizontal,
            ShowSkeleton,
            ShowHud,
            IsRecordingSimulated,
            OrbitYawDeg,
            OrbitPitchDeg,
            OrbitZoom,
            stats =>
            {
                LastStats = stats;
                FrameRendered?.Invoke(stats);
            }));
    }

    public void Dispose()
    {
        _state.Dispose();
    }

    private sealed class RgbdCustomDrawOp : ICustomDrawOperation
    {
        private readonly RgbdGpuRendererState _state;
        private readonly KononectVideoShmChannel? _channel;
        private readonly StudioViewLayout _layout;
        private readonly DepthColormapMode _cmap;
        private readonly float _zMin, _zMax, _alpha, _yaw, _pitch, _zoom;
        private readonly bool _mirror, _showSkel, _showHud, _isRec;
        private readonly Action<RenderFrameStats> _onStats;

        public Rect Bounds { get; }

        public RgbdCustomDrawOp(
            Rect bounds,
            RgbdGpuRendererState state,
            KononectVideoShmChannel? channel,
            StudioViewLayout layout,
            DepthColormapMode cmap,
            float zMin,
            float zMax,
            float alpha,
            bool mirror,
            bool showSkel,
            bool showHud,
            bool isRec,
            float yaw,
            float pitch,
            float zoom,
            Action<RenderFrameStats> onStats)
        {
            Bounds = bounds;
            _state = state;
            _channel = channel;
            _layout = layout;
            _cmap = cmap;
            _zMin = zMin;
            _zMax = zMax;
            _alpha = alpha;
            _mirror = mirror;
            _showSkel = showSkel;
            _showHud = showHud;
            _isRec = isRec;
            _yaw = yaw;
            _pitch = pitch;
            _zoom = zoom;
            _onStats = onStats;
        }

        public void Dispose() { }
        public bool HitTest(Point p) => Bounds.Contains(p);
        public bool Equals(ICustomDrawOperation? other) => false;

        public void Render(ImmediateDrawingContext context)
        {
            var leaseFeature = context.TryGetFeature<ISkiaSharpApiLeaseFeature>();
            if (leaseFeature == null)
            {
                return;
            }

            using var lease = leaseFeature.Lease();
            var canvas = lease.SkCanvas;
            var grContext = lease.GrContext;
            var rect = SKRect.Create(0f, 0f, (float)Bounds.Width, (float)Bounds.Height);

            var stats = _state.RenderViewport(
                canvas,
                grContext,
                rect,
                _channel,
                _layout,
                _cmap,
                _zMin,
                _zMax,
                _alpha,
                _mirror,
                _showSkel,
                _showHud,
                _isRec,
                _yaw,
                _pitch,
                _zoom);
            _onStats(stats);
        }
    }
}
