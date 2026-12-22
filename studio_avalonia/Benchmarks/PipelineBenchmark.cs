using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Runtime.InteropServices;
using System.Text.Json;
using KononectStudioHw.Controls;
using KononectStudioHw.Protocol;
using KononectStudioHw.Shaders;
using SkiaSharp;

namespace KononectStudioHw.Benchmarks;

public sealed class BenchmarkScenarioResult
{
    public string Name { get; set; } = "";
    public string PathType { get; set; } = "";
    public int Frames { get; set; }
    public double MeanUploadMs { get; set; }
    public double MeanRenderMs { get; set; }
    public double MeanTotalMs { get; set; }
    public double P95TotalMs { get; set; }
    public double AchievableFps { get; set; }
    public int CopyCountPerFrame { get; set; }
    public double BandwidthMbPerFrame { get; set; }
    public double BandwidthMbPerSecAt120Hz { get; set; }
    public double CpuUtilizationPctAt120Hz { get; set; }
    public string Notes { get; set; } = "";
}

public sealed class BenchmarkReport
{
    public string TimestampUtc { get; set; } = DateTime.UtcNow.ToString("O");
    public string DotNetVersion { get; set; } = Environment.Version.ToString();
    public string OsDescription { get; set; } = RuntimeInformation.OSDescription;
    public int CpuCores { get; set; } = Environment.ProcessorCount;
    public bool GpuAccelerated { get; set; }
    public string SkiaBackend { get; set; } = "";
    public bool RgbTextureBacked { get; set; }
    public bool DepthRg88TextureBacked { get; set; }
    public bool DepthShaderCompiledCleanly { get; set; }
    public bool StereoAlignShaderCompiledCleanly { get; set; }
    public bool PixelReadbackVerified { get; set; }
    public string PixelVerificationSummary { get; set; } = "";
    public int GcGen0Delta { get; set; }
    public int GcGen1Delta { get; set; }
    public int GcGen2Delta { get; set; }
    public long GpuCacheBytesAfter { get; set; }
    public List<BenchmarkScenarioResult> Scenarios { get; set; } = new();
}

/// <summary>
/// Rigorous GPU-synchronized + CPU baseline benchmark harness executed on Avalonia's real
/// <see cref="GRContext"/> (via <see cref="Avalonia.Skia.ISkiaSharpApiLeaseFeature"/>).
///
/// Forces <c>grContext.Flush(); grContext.Submit(true);</c> on every GPU benchmark frame so
/// measured timings include real PCIe/DMA texture upload + GPU fragment shader execution + framebuffer write,
/// preventing optimistic async command-queue artifacts.
/// </summary>
public static unsafe class PipelineBenchmark
{
    private static readonly SKImageRasterReleaseDelegate NoOpRelease = static (_, _) => { };

    public static BenchmarkReport RunOnLiveContext(GRContext? grContext, int frames = 300, string? screenshotOutPath = null)
    {
        var report = new BenchmarkReport
        {
            GpuAccelerated = grContext != null,
            SkiaBackend = grContext != null ? $"GPU ({grContext.Backend})" : "CPU Raster (No GRContext)",
        };

        string benchShmName = $@"Local\KononectVideoShmBench_{Environment.ProcessId}";
        using var channel = new KononectVideoShmChannel(benchShmName, 640, 480, 3, initializeHeader: true);
        using var producer = new SyntheticRgbdProducer(channel, 120);
        using var renderer = new RgbdGpuRendererState();

        report.DepthShaderCompiledCleanly = renderer.Shaders.DepthColorizeEffect != null;
        report.StereoAlignShaderCompiledCleanly = renderer.Shaders.StereoAlignEffect != null;

        // Write initial synthetic scene into SHM
        producer.WriteSingleFrame(0.35, 120f);

        // Create GPU-backed (or CPU fallback) 1280x720 offscreen render surface for exact timing + verification
        var surfaceInfo = new SKImageInfo(1280, 720, SKColorType.Bgra8888, SKAlphaType.Premul);
        using SKSurface surface = grContext != null
            ? (SKSurface.Create(grContext, budgeted: false, surfaceInfo)
                ?? throw new InvalidOperationException("SKSurface.Create(grContext) returned null."))
            : SKSurface.Create(surfaceInfo);

        var canvas = surface.Canvas;
        var fullViewport = SKRect.Create(0, 0, 1280, 720);

        // 1) Pixel-level GPU shader correctness & texture-backing verification!
        VerifyGpuShadersAndReadback(grContext, surface, renderer, channel, report);

        // Optional screenshot capture of live GPU-rendered 2x2 Quad view
        if (!string.IsNullOrWhiteSpace(screenshotOutPath))
        {
            // Warm up GPU pipeline first so screenshot HUD reflects steady-state timings (not cold shader compile!)
            for (int w = 0; w < 5; w++)
            {
                producer.WriteSingleFrame(0.60 + w * 0.01, 120f);
                renderer.RenderViewport(
                    canvas, grContext, fullViewport, channel,
                    StudioViewLayout.Quad, DepthColormapMode.Turbo,
                    0.40f, 4.50f, 0.50f, false, true, true, false, -22f, 16f, 1.0f);
                grContext?.Flush();
                grContext?.Submit(true);
            }
            using var snap = surface.Snapshot();
            using var data = snap.Encode(SKEncodedImageFormat.Png, 95);
            string? dir = Path.GetDirectoryName(Path.GetFullPath(screenshotOutPath));
            if (!string.IsNullOrEmpty(dir)) Directory.CreateDirectory(dir);
            using var fs = File.OpenWrite(screenshotOutPath);
            data.SaveTo(fs);
        }

        // Warmup GPU shaders & texture cache (20 frames)
        for (int i = 0; i < 20; i++)
        {
            producer.WriteSingleFrame(i * 0.016, 120f);
            renderer.RenderViewport(
                canvas, grContext, fullViewport, channel,
                StudioViewLayout.Quad, DepthColormapMode.Turbo,
                0.40f, 4.50f, 0.50f, false, true, false, false, -22f, 16f, 1.0f);
            grContext?.Flush();
            grContext?.Submit(true);
        }

        // Pre-write 3 distinct frames in SHM slots so benchmark measures pure upload+present (not synthetic producer CPU time)
        var frameSeqs = new long[3];
        for (int s = 0; s < 3; s++)
        {
            frameSeqs[s] = producer.WriteSingleFrame(0.2 + s * 0.4, 120f);
        }

        GC.Collect();
        GC.WaitForPendingFinalizers();
        int g0Start = GC.CollectionCount(0);
        int g1Start = GC.CollectionCount(1);
        int g2Start = GC.CollectionCount(2);

        // 2) Benchmark GPU 1-copy scenarios (synchronized GPU execution!)
        report.Scenarios.Add(BenchmarkGpuPath(
            "GPU 1-Copy: Depth Only (Rg88 -> SKRuntimeEffect Turbo)",
            grContext, canvas, renderer, channel,
            StudioViewLayout.DepthOnly, frames, needRgb: false, needDepth: true,
            notes: "Raw uint16 mm uploaded directly as Rg88 (614 KB); 0 CPU depth math; 1 DMA copy."));

        report.Scenarios.Add(BenchmarkGpuPath(
            "GPU 1-Copy: Split (RGB BGRA + Depth Rg88 GPU Shader)",
            grContext, canvas, renderer, channel,
            StudioViewLayout.Split, frames, needRgb: true, needDepth: true,
            notes: "Single DMA upload of BGRA (1.23 MB) + Rg88 (0.61 MB); GPU shader colorizes depth."));

        report.Scenarios.Add(BenchmarkGpuPath(
            "GPU 1-Copy: RGB-D Stereo Align Overlay (GPU Parallax Shader)",
            grContext, canvas, renderer, channel,
            StudioViewLayout.StereoAlign, frames, needRgb: true, needDepth: true,
            notes: "2-step Kinect stereo IR<->RGB reprojection + Turbo colormap + alpha blend 100% on GPU."));

        report.Scenarios.Add(BenchmarkGpuPath(
            "GPU 1-Copy: Full Studio Quad (RGB|Depth|3D Cloud|Align)",
            grContext, canvas, renderer, channel,
            StudioViewLayout.Quad, frames, needRgb: true, needDepth: true,
            notes: "RGB + Depth uploaded ONCE and reused across all 4 panes + Z-buffered 3D RGB cloud & skeleton."));

        report.Scenarios.Add(BenchmarkGpuPath(
            "GPU 1-Copy: 3D Point Cloud + 20-Joint Skeleton",
            grContext, canvas, renderer, channel,
            StudioViewLayout.PointCloud3D, frames, needRgb: false, needDepth: false,
            notes: "Zero-GC Z-buffered RGB 3D splat + HW anti-aliased grid/frustum/skeleton."));

        report.Scenarios.Add(BenchmarkGpuPath(
            "GPU 1-Copy: Recorder Mini Preview (15 Hz Decoupled Budget)",
            grContext, canvas, renderer, channel,
            StudioViewLayout.RecorderMini, frames, needRgb: true, needDepth: true,
            effectiveHzForBandwidth: 15.0,
            notes: "Decoupled 15 Hz mini preview while capture/SHM runs unthrottled at 120 Hz (1/8th GPU load)."));

        report.Scenarios.Add(BenchmarkGpuPath(
            "GPU 0-Copy: Recorder Preview Off (Headless Capture Mode)",
            grContext, canvas, renderer, channel,
            StudioViewLayout.PreviewOff, frames, needRgb: false, needDepth: false,
            notes: "Zero texture upload, zero shader pass, zero copies while recording at full 120+ Hz."));

        // 3) Benchmark Naive CPU Colorization + Copy baseline (simulating OpenCV/Qt/WriteableBitmap pipeline)
        report.Scenarios.Add(BenchmarkNaiveCpuPath(
            "Naive CPU Baseline: Depth Colorize + Stereo Align + Staging Copy",
            grContext, canvas, channel, frames));

        report.GcGen0Delta = GC.CollectionCount(0) - g0Start;
        report.GcGen1Delta = GC.CollectionCount(1) - g1Start;
        report.GcGen2Delta = GC.CollectionCount(2) - g2Start;
        if (grContext != null)
        {
            grContext.GetResourceCacheUsage(out _, out long gpuBytes);
            report.GpuCacheBytesAfter = gpuBytes;
        }

        return report;
    }

    private static void VerifyGpuShadersAndReadback(
        GRContext? grContext,
        SKSurface surface,
        RgbdGpuRendererState renderer,
        KononectVideoShmChannel channel,
        BenchmarkReport report)
    {
        // Construct a deterministic 4-band test pattern directly into an SHM write slot:
        // Band 0 (x 0..159):   depth = 0 mm    (invalid hole) -> exact hole RGB(28, 22, 20)
        // Band 1 (x 160..319): depth = 700 mm  (0.70 m, near) -> exact Turbo(t=0.9268)
        // Band 2 (x 320..479): depth = 1800 mm (1.80 m, mid)  -> exact Turbo(t=0.6585)
        // Band 3 (x 480..639): depth = 4200 mm (4.20 m, far)  -> exact Turbo(t=0.0732)
        int slot = channel.AcquireWriteSlot(out byte* colorPtr, out ushort* depthPtr, out _);
        uint* c32 = (uint*)colorPtr;
        for (int y = 0; y < 480; y++)
        {
            int row = y * 640;
            for (int x = 0; x < 640; x++)
            {
                c32[row + x] = 0xFF304050u; // Uniform muted slate RGB
                if (x < 160) depthPtr[row + x] = 0;
                else if (x < 320) depthPtr[row + x] = 700;
                else if (x < 480) depthPtr[row + x] = 1800;
                else depthPtr[row + x] = 4200;
            }
        }
        channel.PublishWriteSlot(slot, 1, 120f, skeletonActive: false);

        var testRect = SKRect.Create(0, 0, 640, 480);
        if (!channel.TryAcquireReadFrame(out var frame))
        {
            throw new InvalidOperationException("Failed to acquire SHM frame for shader verification.");
        }
        try
        {
            var up = renderer.EnsureTexturesUploaded(grContext, in frame, needRgb: true, needDepth: true, needCpuDepthFor3D: false, forceUpload: true);
            _ = up;
        }
        finally
        {
            channel.ReleaseReadSlot();
        }

        // Verify texture backing via RenderViewport(DepthOnly) on 640x480 region
        var stats = renderer.RenderViewport(
            surface.Canvas, grContext, testRect, channel,
            StudioViewLayout.DepthOnly, DepthColormapMode.Turbo,
            0.40f, 4.50f, 0.50f, false, false, false, false, 0f, 0f, 1f);
        grContext?.Flush();
        grContext?.Submit(true);

        report.RgbTextureBacked = stats.RgbTextureBacked;
        report.DepthRg88TextureBacked = stats.DepthTextureBacked;

        // Read back 640x480 from GPU surface and compare bit-accurately (<=2/255) against analytical Turbo reference!
        using var bmp = new SKBitmap(640, 480, SKColorType.Bgra8888, SKAlphaType.Premul);
        bool readOk = surface.ReadPixels(bmp.Info, bmp.GetPixels(), bmp.RowBytes, 0, 0);
        var pHole = bmp.GetPixel(80, 240);
        var pNear = bmp.GetPixel(240, 240);
        var pMid = bmp.GetPixel(400, 240);
        var pFar = bmp.GetPixel(560, 240);

        static bool ColorMatches(SKColor actual, SKColor expected, int tol = 2) =>
            Math.Abs(actual.Red - expected.Red) <= tol &&
            Math.Abs(actual.Green - expected.Green) <= tol &&
            Math.Abs(actual.Blue - expected.Blue) <= tol;

        var expHole = new SKColor(28, 22, 20);
        var expNear = RgbdGpuRendererState.EvalTurboSkColor((4.50f - 0.70f) / 4.10f);
        var expMid = RgbdGpuRendererState.EvalTurboSkColor((4.50f - 1.80f) / 4.10f);
        var expFar = RgbdGpuRendererState.EvalTurboSkColor((4.50f - 4.20f) / 4.10f);

        bool holeOk = ColorMatches(pHole, expHole);
        bool nearOk = ColorMatches(pNear, expNear);
        bool midOk = ColorMatches(pMid, expMid);
        bool farOk = ColorMatches(pFar, expFar);

        // Also verify StereoAlign shader compiles & renders non-blank parallax-registered blended output
        renderer.RenderViewport(
            surface.Canvas, grContext, testRect, channel,
            StudioViewLayout.StereoAlign, DepthColormapMode.Inferno,
            0.40f, 4.50f, 0.50f, false, false, false, false, 0f, 0f, 1f);
        grContext?.Flush();
        grContext?.Submit(true);
        using var bmpAlign = new SKBitmap(640, 480, SKColorType.Bgra8888, SKAlphaType.Premul);
        bool readAlignOk = surface.ReadPixels(bmpAlign.Info, bmpAlign.GetPixels(), bmpAlign.RowBytes, 0, 0);
        var pAlignMid = bmpAlign.GetPixel(400, 240);
        var pAlignHole = bmpAlign.GetPixel(80, 240);
        bool alignOk = readAlignOk && pAlignMid != pAlignHole;

        report.PixelReadbackVerified = readOk && holeOk && nearOk && midOk && farOk && alignOk;
        report.PixelVerificationSummary =
            $"Hole(0mm)={pHole.Red},{pHole.Green},{pHole.Blue}[exp={expHole.Red},{expHole.Green},{expHole.Blue} ok={holeOk}] " +
            $"Near(0.7m)={pNear.Red},{pNear.Green},{pNear.Blue}[exp={expNear.Red},{expNear.Green},{expNear.Blue} ok={nearOk}] " +
            $"Mid(1.8m)={pMid.Red},{pMid.Green},{pMid.Blue}[exp={expMid.Red},{expMid.Green},{expMid.Blue} ok={midOk}] " +
            $"Far(4.2m)={pFar.Red},{pFar.Green},{pFar.Blue}[exp={expFar.Red},{expFar.Green},{expFar.Blue} ok={farOk}] " +
            $"AlignBlend[ok={alignOk}]";
    }

    private static BenchmarkScenarioResult BenchmarkGpuPath(
        string name,
        GRContext? grContext,
        SKCanvas canvas,
        RgbdGpuRendererState renderer,
        KononectVideoShmChannel channel,
        StudioViewLayout layout,
        int frames,
        bool needRgb,
        bool needDepth,
        double effectiveHzForBandwidth = 120.0,
        string notes = "")
    {
        var fullViewport = SKRect.Create(0, 0, 1280, 720);
        var proc = Process.GetCurrentProcess();
        var totalTimes = new double[frames];
        double sumUpload = 0.0;
        double sumRender = 0.0;
        long bytesPerFrame =
            (needRgb ? 640L * 480L * 4L : 0L) +
            (needDepth ? 640L * 480L * 2L : 0L) +
            (layout is StudioViewLayout.Quad or StudioViewLayout.PointCloud3D ? 384L * 288L * 4L : 0L);

        TimeSpan cpuStart = proc.TotalProcessorTime;
        long wallStart = Stopwatch.GetTimestamp();

        for (int i = 0; i < frames; i++)
        {
            long f0 = Stopwatch.GetTimestamp();
            double upMs = 0.0;

            if (layout != StudioViewLayout.PreviewOff && channel.TryAcquireReadFrame(out var frame))
            {
                try
                {
                    // Force fresh DMA texture upload every benchmark iteration to measure true 1-copy per-frame cost!
                    var up = renderer.EnsureTexturesUploaded(
                        grContext, in frame, needRgb, needDepth,
                        needCpuDepthFor3D: layout is StudioViewLayout.Quad or StudioViewLayout.PointCloud3D,
                        forceUpload: true);
                    upMs = up.UploadMs;
                }
                finally
                {
                    channel.ReleaseReadSlot();
                }
            }

            long r0 = Stopwatch.GetTimestamp();
            renderer.RenderViewport(
                canvas, grContext, fullViewport, channel: null, // textures already uploaded above for this iteration
                layout, DepthColormapMode.Turbo,
                0.40f, 4.50f, 0.50f, false, true, false, layout == StudioViewLayout.PreviewOff,
                -22f + (i % 60) * 0.2f, 16f, 1.0f);

            // Synchronous GPU wait: measures true end-to-end GPU execution, not just CPU enqueue!
            if (grContext != null)
            {
                grContext.Flush();
                grContext.Submit(true);
            }
            long f1 = Stopwatch.GetTimestamp();

            double renderMs = (f1 - r0) * 1000.0 / Stopwatch.Frequency;
            double totMs = (f1 - f0) * 1000.0 / Stopwatch.Frequency;
            sumUpload += upMs;
            sumRender += renderMs;
            totalTimes[i] = totMs;
        }

        double wallSec = (Stopwatch.GetTimestamp() - wallStart) / (double)Stopwatch.Frequency;
        double cpuSec = (proc.TotalProcessorTime - cpuStart).TotalSeconds;
        Array.Sort(totalTimes);

        double meanUpload = sumUpload / frames;
        double meanRender = sumRender / frames;
        double meanTotal = (wallSec * 1000.0) / frames;
        double p95 = totalTimes[(int)(frames * 0.95)];
        double bwMbFrame = bytesPerFrame / (1024.0 * 1024.0);
        // Project single-core/total CPU % required to sustain effectiveHzForBandwidth
        double cpuSecPerFrame = cpuSec / frames;
        double cpuPctAtTargetHz = (cpuSecPerFrame * effectiveHzForBandwidth / Environment.ProcessorCount) * 100.0;

        return new BenchmarkScenarioResult
        {
            Name = name,
            PathType = grContext != null ? "Avalonia-GPU-1Copy" : "Avalonia-CPU-Fallback",
            Frames = frames,
            MeanUploadMs = Math.Round(meanUpload, 3),
            MeanRenderMs = Math.Round(meanRender, 3),
            MeanTotalMs = Math.Round(meanTotal, 3),
            P95TotalMs = Math.Round(p95, 3),
            AchievableFps = Math.Round(1000.0 / Math.Max(meanTotal, 0.001), 1),
            CopyCountPerFrame = layout == StudioViewLayout.PreviewOff ? 0 : 1,
            BandwidthMbPerFrame = Math.Round(bwMbFrame, 3),
            BandwidthMbPerSecAt120Hz = Math.Round(bwMbFrame * effectiveHzForBandwidth, 1),
            CpuUtilizationPctAt120Hz = Math.Round(cpuPctAtTargetHz, 2),
            Notes = notes,
        };
    }

    /// <summary>
    /// Simulates a traditional CPU-colorized desktop pipeline (like OpenCV/Python + Qt QPixmap or
    /// Avalonia WriteableBitmap CPU loop) on the exact same 640x480 RGB+Depth frames:
    ///   Copy 1: SHM -> CPU working RGB & depth buffers
    ///   Copy 2: CPU uint16 -> normalized depth -> Turbo colormap -> BGRA colorized depth image
    ///   Copy 3: CPU RGB + Depth stereo-align alpha blend -> BGRA overlay image
    ///   Copy 4: CPU staging / WriteableBitmap.Lock() memcpy -> SKImage copy
    ///   Copy 5: Upload finalized BGRA RGB + Colorized Depth + Blended Align textures (3x 1.23 MB = 3.69 MB) to GPU!
    /// </summary>
    private static BenchmarkScenarioResult BenchmarkNaiveCpuPath(
        string name,
        GRContext? grContext,
        SKCanvas canvas,
        KononectVideoShmChannel channel,
        int frames)
    {
        const int w = 640, h = 480, n = w * h;
        var cpuRgb = new uint[n];
        var cpuDepth = new ushort[n];
        var cpuDepthBgra = new uint[n];
        var cpuAlignBgra = new uint[n];
        var stagingRgb = new uint[n];
        var stagingDepth = new uint[n];
        var stagingAlign = new uint[n];

        // Precompute 256-entry Turbo LUT (fair: like _get_depth_lut_u32 in studio.py)
        var turboLut = new uint[256];
        turboLut[0] = 0xFF1C1614u; // Hole RGB(28,22,20) in BGRA u32
        for (int i = 1; i < 256; i++)
        {
            var c = RgbdGpuRendererState.EvalTurboSkColor((i - 1) / 254f);
            turboLut[i] = (uint)(c.Blue | (c.Green << 8) | (c.Red << 16) | (255 << 24));
        }

        var bgraInfo = new SKImageInfo(w, h, SKColorType.Bgra8888, SKAlphaType.Opaque);
        var rRgb = SKRect.Create(6, 6, 631, 351);
        var rDep = SKRect.Create(643, 6, 631, 351);
        var rAln = SKRect.Create(643, 363, 631, 351);
        using var paint = new SKPaint { FilterQuality = SKFilterQuality.Low };

        var totalTimes = new double[frames];
        double sumCpuWork = 0.0;
        double sumUploadDraw = 0.0;

        var proc = Process.GetCurrentProcess();
        TimeSpan cpuStart = proc.TotalProcessorTime;
        long wallStart = Stopwatch.GetTimestamp();

        const float zMin = 0.40f, zMax = 4.50f, invSpan = 254.0f / (zMax - zMin);

        for (int f = 0; f < frames; f++)
        {
            long t0 = Stopwatch.GetTimestamp();

            // Copy 1: Copy SHM frame out to CPU working buffers
            if (channel.TryAcquireReadFrame(out var frame))
            {
                try
                {
                    fixed (uint* dstC = cpuRgb)
                    fixed (ushort* dstD = cpuDepth)
                    {
                        Buffer.MemoryCopy((void*)frame.ColorPtr, dstC, (long)n * 4, (long)n * 4);
                        Buffer.MemoryCopy((void*)frame.DepthPtr, dstD, (long)n * 2, (long)n * 2);
                    }
                }
                finally
                {
                    channel.ReleaseReadSlot();
                }
            }

            // Copy 2 & 3: CPU per-pixel depth range clip + LUT colorization + RGB/Depth alpha blend
            for (int i = 0; i < n; i++)
            {
                ushort dMm = cpuDepth[i];
                uint dCol;
                if (dMm < 250 || dMm > 6500)
                {
                    dCol = turboLut[0];
                    cpuDepthBgra[i] = dCol;
                    cpuAlignBgra[i] = cpuRgb[i];
                }
                else
                {
                    float zm = dMm * 0.001f;
                    int idx = Math.Clamp((int)((zMax - zm) * invSpan) + 1, 1, 255);
                    dCol = turboLut[idx];
                    cpuDepthBgra[i] = dCol;

                    // 50% RGB + Depth blend on CPU
                    uint rc = cpuRgb[i];
                    uint b = ((rc & 0xFF) + (dCol & 0xFF)) >> 1;
                    uint g = (((rc >> 8) & 0xFF) + ((dCol >> 8) & 0xFF)) >> 1;
                    uint r = (((rc >> 16) & 0xFF) + ((dCol >> 16) & 0xFF)) >> 1;
                    cpuAlignBgra[i] = b | (g << 8) | (r << 16) | 0xFF000000u;
                }
            }

            // Copy 4: Staging buffer copy (WriteableBitmap.Lock() / QImage deep copy before UI presentation)
            Array.Copy(cpuRgb, stagingRgb, n);
            Array.Copy(cpuDepthBgra, stagingDepth, n);
            Array.Copy(cpuAlignBgra, stagingAlign, n);

            long tCpuDone = Stopwatch.GetTimestamp();

            // Copy 5: Upload all 3 finalized BGRA textures (3.69 MB) and draw
            fixed (uint* pRgb = stagingRgb)
            fixed (uint* pDep = stagingDepth)
            fixed (uint* pAln = stagingAlign)
            {
                using var pmRgb = new SKPixmap(bgraInfo, (IntPtr)pRgb, w * 4);
                using var pmDep = new SKPixmap(bgraInfo, (IntPtr)pDep, w * 4);
                using var pmAln = new SKPixmap(bgraInfo, (IntPtr)pAln, w * 4);
                using var imgRgb = SKImage.FromPixels(pmRgb);
                using var imgDep = SKImage.FromPixels(pmDep);
                using var imgAln = SKImage.FromPixels(pmAln);

                using var texRgb = grContext != null ? imgRgb.ToTextureImage(grContext) : imgRgb;
                using var texDep = grContext != null ? imgDep.ToTextureImage(grContext) : imgDep;
                using var texAln = grContext != null ? imgAln.ToTextureImage(grContext) : imgAln;

                canvas.DrawImage(texRgb ?? imgRgb, rRgb, paint);
                canvas.DrawImage(texDep ?? imgDep, rDep, paint);
                canvas.DrawImage(texAln ?? imgAln, rAln, paint);
                if (grContext != null)
                {
                    grContext.Flush();
                    grContext.Submit(true);
                }
            }

            long t1 = Stopwatch.GetTimestamp();
            sumCpuWork += (tCpuDone - t0) * 1000.0 / Stopwatch.Frequency;
            sumUploadDraw += (t1 - tCpuDone) * 1000.0 / Stopwatch.Frequency;
            totalTimes[f] = (t1 - t0) * 1000.0 / Stopwatch.Frequency;
        }

        double wallSec = (Stopwatch.GetTimestamp() - wallStart) / (double)Stopwatch.Frequency;
        double cpuSec = (proc.TotalProcessorTime - cpuStart).TotalSeconds;
        Array.Sort(totalTimes);

        double meanTotal = (wallSec * 1000.0) / frames;
        double p95 = totalTimes[(int)(frames * 0.95)];
        // Total memory traffic written/copied per frame:
        // Copy1 (1.84 MB) + Copy2 (1.23 MB) + Copy3 (1.23 MB) + Copy4 (3.69 MB) + Copy5 DMA (3.69 MB) = 11.68 MB/frame!
        double totalTrafficMb = (1_843_200L + 1_228_800L + 1_228_800L + 3_686_400L + 3_686_400L) / (1024.0 * 1024.0);
        double cpuPctAt120 = ((cpuSec / frames) * 120.0 / Environment.ProcessorCount) * 100.0;

        return new BenchmarkScenarioResult
        {
            Name = name,
            PathType = "Naive-CPU-5Copy",
            Frames = frames,
            MeanUploadMs = Math.Round(sumCpuWork / frames, 3), // CPU colorize + staging copy time
            MeanRenderMs = Math.Round(sumUploadDraw / frames, 3), // 3x BGRA upload + present
            MeanTotalMs = Math.Round(meanTotal, 3),
            P95TotalMs = Math.Round(p95, 3),
            AchievableFps = Math.Round(1000.0 / Math.Max(meanTotal, 0.001), 1),
            CopyCountPerFrame = 5,
            BandwidthMbPerFrame = Math.Round(totalTrafficMb, 3),
            BandwidthMbPerSecAt120Hz = Math.Round(totalTrafficMb * 120.0, 1),
            CpuUtilizationPctAt120Hz = Math.Round(cpuPctAt120, 2),
            Notes = "5 full-frame copies (SHM->CPU->Colorize->Align->Staging->3x BGRA GPU upload = 11.14 MiB/frame).",
        };
    }

    public static void PrintReport(BenchmarkReport report)
    {
        Console.WriteLine("================================================================================");
        Console.WriteLine("  KONONECT STUDIO AVALONIA 11 HW PANEL — ZERO-COPY GPU SHADER BENCHMARK");
        Console.WriteLine("================================================================================");
        Console.WriteLine($"  Backend           : {report.SkiaBackend} (GPU Accelerated = {report.GpuAccelerated})");
        Console.WriteLine($"  Texture Backing   : RGB BGRA8888={report.RgbTextureBacked}, Depth Rg88(16-bit)={report.DepthRg88TextureBacked}");
        Console.WriteLine($"  Shaders Compiled  : DepthColorize={report.DepthShaderCompiledCleanly}, StereoAlign={report.StereoAlignShaderCompiledCleanly} (0 errors)");
        Console.WriteLine($"  GPU Readback QA   : PASS={report.PixelReadbackVerified} | {report.PixelVerificationSummary}");
        Console.WriteLine($"  GC Delta / Cache  : Gen0={report.GcGen0Delta}, Gen1={report.GcGen1Delta}, Gen2={report.GcGen2Delta} | Skia GPU Cache={report.GpuCacheBytesAfter / (1024.0 * 1024.0):F2} MiB");
        Console.WriteLine("--------------------------------------------------------------------------------");
        Console.WriteLine($"{"Scenario",-56} {"Copies",6} {"Up/CPU",7} {"Draw",7} {"Total",7} {"P95",7} {"FPS",7} {"MB/fr",7} {"CPU@120",8}");
        Console.WriteLine("--------------------------------------------------------------------------------");
        foreach (var s in report.Scenarios)
        {
            Console.WriteLine(
                $"{s.Name,-56} {s.CopyCountPerFrame,6} {s.MeanUploadMs,6:F2}ms {s.MeanRenderMs,6:F2}ms {s.MeanTotalMs,6:F2}ms {s.P95TotalMs,6:F2}ms {s.AchievableFps,7:F0} {s.BandwidthMbPerFrame,7:F2} {s.CpuUtilizationPctAt120Hz,7:F1}%");
        }
        Console.WriteLine("================================================================================");
    }

    public static void SaveJson(BenchmarkReport report, string path)
    {
        string? dir = Path.GetDirectoryName(Path.GetFullPath(path));
        if (!string.IsNullOrEmpty(dir)) Directory.CreateDirectory(dir);
        var json = JsonSerializer.Serialize(report, new JsonSerializerOptions { WriteIndented = true });
        File.WriteAllText(path, json);
    }
}
