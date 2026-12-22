using System;
using System.IO;
using System.Threading.Tasks;
using Avalonia.Controls;
using Avalonia.Controls.Primitives;
using Avalonia.Interactivity;
using Avalonia.Threading;
using KononectStudioHw.Benchmarks;
using KononectStudioHw.Controls;
using KononectStudioHw.Protocol;
using KononectStudioHw.Shaders;

namespace KononectStudioHw;

public sealed class AppLaunchOptions
{
    public bool RunBenchmarkAndExit { get; set; }
    public int BenchmarkFrames { get; set; } = 300;
    public string? BenchmarkOutJson { get; set; }
    public string? GrabScreenshotPath { get; set; }
    public bool ExternalShmOnly { get; set; }
}

public partial class MainWindow : Window
{
    private readonly AppLaunchOptions _options;
    private KononectVideoShmChannel? _shmChannel;
    private SyntheticRgbdProducer? _producer;
    private DispatcherTimer? _presentTimer;
    private bool _automatedTaskStarted;
    private bool _isRecSimulated;

    public MainWindow() : this(new AppLaunchOptions()) { }

    public MainWindow(AppLaunchOptions options)
    {
        _options = options;
        InitializeComponent();

        HwViewport.FrameRendered += OnViewportFrameRendered;
        Opened += OnWindowOpened;
        Closed += OnWindowClosed;

        if (_options.RunBenchmarkAndExit)
        {
            // Keep window unobtrusive while acquiring Avalonia's real ANGLE/OpenGL GRContext
            ShowInTaskbar = false;
            Opacity = 0.01;
            Width = 640;
            Height = 480;
        }
    }

    private void OnWindowOpened(object? sender, EventArgs e)
    {
        if (_options.RunBenchmarkAndExit)
        {
            StartAutomatedBenchmark();
            return;
        }

        _shmChannel = new KononectVideoShmChannel(
            KononectVideoShmChannel.DefaultMapName,
            KononectVideoShmChannel.DefaultWidth,
            KononectVideoShmChannel.DefaultHeight,
            KononectVideoShmChannel.DefaultSlotCount,
            initializeHeader: !_options.ExternalShmOnly);
        HwViewport.AttachChannel(_shmChannel);

        if (!_options.ExternalShmOnly)
        {
            _producer = new SyntheticRgbdProducer(_shmChannel, targetHz: 120);
            _producer.Start();
            CmbFeed.SelectedIndex = 0;
        }
        else
        {
            CmbFeed.SelectedIndex = 2;
        }

        SyncControlsToPanel();

        _presentTimer = new DispatcherTimer
        {
            Interval = TimeSpan.FromMilliseconds(16), // ~60 Hz Studio presentation decoupled from 120 Hz SHM capture
        };
        _presentTimer.Tick += (_, _) => HwViewport.InvalidateVisual();
        _presentTimer.Start();

        if (!string.IsNullOrWhiteSpace(_options.GrabScreenshotPath))
        {
            ScheduleOneShotScreenshot(_options.GrabScreenshotPath);
        }
    }

    private void StartAutomatedBenchmark()
    {
        if (_automatedTaskStarted) return;
        _automatedTaskStarted = true;

        // Hook into Avalonia's actual render pass so PipelineBenchmark runs on the real ANGLE/GL GRContext
        HwViewport.SetOneShotGpuHook((grContext, _, _) =>
        {
            int exitCode = 0;
            try
            {
                var report = PipelineBenchmark.RunOnLiveContext(
                    grContext,
                    frames: _options.BenchmarkFrames,
                    screenshotOutPath: _options.GrabScreenshotPath);
                PipelineBenchmark.PrintReport(report);

                if (!string.IsNullOrWhiteSpace(_options.BenchmarkOutJson))
                {
                    PipelineBenchmark.SaveJson(report, _options.BenchmarkOutJson);
                    Console.WriteLine($"Saved JSON benchmark report -> {Path.GetFullPath(_options.BenchmarkOutJson)}");
                }

                if (!report.DepthShaderCompiledCleanly || !report.StereoAlignShaderCompiledCleanly || !report.PixelReadbackVerified)
                {
                    Console.Error.WriteLine("BENCHMARK VERIFICATION FAILED: shader compile or GPU pixel readback assertion did not pass.");
                    exitCode = 2;
                }
            }
            catch (Exception ex)
            {
                Console.Error.WriteLine($"BENCHMARK EXCEPTION: {ex}");
                exitCode = 1;
            }
            finally
            {
                Program.ExitCode = exitCode;
                Dispatcher.UIThread.Post(Close);
            }
        });
    }

    private void ScheduleOneShotScreenshot(string outPath)
    {
        Task.Delay(450).ContinueWith(_ =>
        {
            Dispatcher.UIThread.Post(() =>
            {
                HwViewport.SetOneShotGpuHook((grContext, _, _) =>
                {
                    try
                    {
                        var report = PipelineBenchmark.RunOnLiveContext(grContext, frames: 5, screenshotOutPath: outPath);
                        Console.WriteLine($"KONONECT_AVALONIA_SCREENSHOT_OK path={Path.GetFullPath(outPath)} backend={report.SkiaBackend}");
                    }
                    finally
                    {
                        Dispatcher.UIThread.Post(Close);
                    }
                });
            });
        });
    }

    private void OnViewportFrameRendered(RenderFrameStats stats)
    {
        if (_options.RunBenchmarkAndExit) return;

        Dispatcher.UIThread.Post(() =>
        {
            string texFlags = $"RGB-GPU:{(stats.RgbTextureBacked ? "Y" : "N")} · DepthRg88-GPU:{(stats.DepthTextureBacked ? "Y" : "N")}";
            TxtBackendBadge.Text = $"{stats.BackendName} · {texFlags}";
            TxtStatusLine.Text =
                $"Seq #{stats.FrameSeq} | SHM Producer {(_producer != null ? $"{_producer.MeasuredFps:F0}" : $"{stats.SourceFps:F0}")} Hz | " +
                $"Present {stats.PresentFps:F1} FPS | Upload {stats.UploadMs:F2} ms | GPU Draw {stats.DrawMs:F2} ms | " +
                $"Copies/fr: {stats.CopyCount} ({stats.UploadedBytes / 1024.0:F0} KB)";
        }, DispatcherPriority.Background);
    }

    private void OnControlChanged(object? sender, RoutedEventArgs e)
    {
        SyncControlsToPanel();
    }

    private void OnSliderChanged(object? sender, RangeBaseValueChangedEventArgs e)
    {
        SyncControlsToPanel();
    }

    private void OnFeedModeChanged(object? sender, SelectionChangedEventArgs e)
    {
        if (_shmChannel == null) return;
        int idx = CmbFeed.SelectedIndex;
        if (idx == 2)
        {
            _producer?.Stop();
            _producer?.Dispose();
            _producer = null;
            TxtShmBadge.Text = $"SHM External Reader: {KononectVideoShmChannel.DefaultMapName}";
        }
        else
        {
            int hz = idx == 1 ? 60 : 120;
            if (_producer == null)
            {
                _producer = new SyntheticRgbdProducer(_shmChannel, hz);
                _producer.Start();
            }
            else
            {
                _producer.TargetHz = hz;
            }
            TxtShmBadge.Text = $"SHM: {KononectVideoShmChannel.DefaultMapName} ({hz} Hz synth)";
        }
    }

    private void OnToggleRecClick(object? sender, RoutedEventArgs e)
    {
        _isRecSimulated = !_isRecSimulated;
        BtnToggleRec.Content = _isRecSimulated ? "Sim REC: ON ●" : "Sim REC: OFF";
        HwViewport.IsRecordingSimulated = _isRecSimulated;
        HwViewport.InvalidateVisual();
    }

    private void OnRunBenchmarkClick(object? sender, RoutedEventArgs e)
    {
        BtnRunBench.IsEnabled = false;
        TxtStatusLine.Text = "Running synchronous GPU 1-copy vs CPU 5-copy benchmark on active GRContext...";
        HwViewport.SetOneShotGpuHook((grContext, _, _) =>
        {
            try
            {
                var report = PipelineBenchmark.RunOnLiveContext(grContext, frames: 150);
                PipelineBenchmark.PrintReport(report);
                var gpuSplit = report.Scenarios.Find(s => s.Name.Contains("Split"));
                var cpuBase = report.Scenarios.Find(s => s.PathType == "Naive-CPU-5Copy");
                Dispatcher.UIThread.Post(() =>
                {
                    if (gpuSplit != null && cpuBase != null)
                    {
                        double speedup = cpuBase.MeanTotalMs / Math.Max(gpuSplit.MeanTotalMs, 0.001);
                        TxtStatusLine.Text =
                            $"BENCH PASS ({report.SkiaBackend}): GPU 1-Copy Split = {gpuSplit.MeanTotalMs:F2} ms ({gpuSplit.AchievableFps:F0} FPS) " +
                            $"vs Naive CPU 5-Copy = {cpuBase.MeanTotalMs:F2} ms ({cpuBase.AchievableFps:F0} FPS) -> {speedup:F1}x faster! [QA={report.PixelReadbackVerified}]";
                    }
                    BtnRunBench.IsEnabled = true;
                });
            }
            catch (Exception ex)
            {
                Dispatcher.UIThread.Post(() =>
                {
                    TxtStatusLine.Text = $"Benchmark error: {ex.Message}";
                    BtnRunBench.IsEnabled = true;
                });
            }
        });
    }

    private void SyncControlsToPanel()
    {
        if (HwViewport == null || CmbLayout == null || CmbColormap == null) return;

        var layout = (StudioViewLayout)Math.Clamp(CmbLayout.SelectedIndex, 0, 6);
        HwViewport.LayoutMode = layout;
        HwViewport.ColormapMode = (DepthColormapMode)Math.Clamp(CmbColormap.SelectedIndex, 0, 3);

        float zMin = (float)SldZMin.Value;
        float zMax = MathF.Max((float)SldZMax.Value, zMin + 0.15f);
        HwViewport.ZMinMeters = zMin;
        HwViewport.ZMaxMeters = zMax;
        HwViewport.AlignAlpha = (float)SldAlpha.Value;
        HwViewport.MirrorHorizontal = ChkMirror.IsChecked == true;
        HwViewport.ShowSkeleton = ChkSkeleton.IsChecked == true;
        HwViewport.ShowHud = ChkHud.IsChecked == true;
        TxtZRange.Text = $"Z: {zMin:F2}-{zMax:F2}m";

        // Decouple presentation cadence by debug mode:
        // - Recorder Preview Off: 500 ms (2 Hz status ping, 0 texture uploads!)
        // - Recorder Mini: 66 ms (15 Hz ultra-lightweight debug preview!)
        // - Studio interactive modes: 16 ms (~60 Hz silky presentation!)
        if (_presentTimer != null)
        {
            _presentTimer.Interval = layout switch
            {
                StudioViewLayout.PreviewOff => TimeSpan.FromMilliseconds(500),
                StudioViewLayout.RecorderMini => TimeSpan.FromMilliseconds(66),
                _ => TimeSpan.FromMilliseconds(16),
            };
        }

        HwViewport.InvalidateVisual();
    }

    private void OnWindowClosed(object? sender, EventArgs e)
    {
        _presentTimer?.Stop();
        _producer?.Dispose();
        _shmChannel?.Dispose();
        HwViewport.Dispose();
    }
}
