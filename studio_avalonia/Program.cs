using System;
using Avalonia;

namespace KononectStudioHw;

internal static class Program
{
    public static AppLaunchOptions LaunchOptions { get; } = new();
    public static int ExitCode { get; set; }

    [STAThread]
    public static int Main(string[] args)
    {
        for (int i = 0; i < args.Length; i++)
        {
            string arg = args[i];
            if (string.Equals(arg, "--benchmark", StringComparison.OrdinalIgnoreCase))
            {
                LaunchOptions.RunBenchmarkAndExit = true;
            }
            else if (string.Equals(arg, "--frames", StringComparison.OrdinalIgnoreCase) && i + 1 < args.Length &&
                     int.TryParse(args[i + 1], out int frames) && frames > 0)
            {
                LaunchOptions.BenchmarkFrames = frames;
                i++;
            }
            else if (string.Equals(arg, "--bench-out", StringComparison.OrdinalIgnoreCase) && i + 1 < args.Length)
            {
                LaunchOptions.BenchmarkOutJson = args[++i];
            }
            else if (string.Equals(arg, "--grab-screenshot", StringComparison.OrdinalIgnoreCase) && i + 1 < args.Length)
            {
                LaunchOptions.GrabScreenshotPath = args[++i];
            }
            else if (string.Equals(arg, "--shm-only", StringComparison.OrdinalIgnoreCase))
            {
                LaunchOptions.ExternalShmOnly = true;
            }
        }

        BuildAvaloniaApp().StartWithClassicDesktopLifetime(args);
        return ExitCode;
    }

    public static AppBuilder BuildAvaloniaApp() =>
        AppBuilder.Configure<App>()
            .UsePlatformDetect()
            .With(new Win32PlatformOptions
            {
                RenderingMode = new[]
                {
                    Win32RenderingMode.AngleEgl,
                    Win32RenderingMode.Wgl,
                    Win32RenderingMode.Software,
                },
            })
            .WithInterFont()
            .LogToTrace();
}
