using System;
using System.IO;
using Avalonia;

namespace KononectInstaller;

internal static class Program
{
    public static string? GrabScreenshotPath { get; private set; }

    [STAThread]
    public static int Main(string[] args)
    {
        bool smokeTest = false;
        string? smokeOut = null;

        for (int i = 0; i < args.Length; i++)
        {
            if (string.Equals(args[i], "--smoke-test", StringComparison.OrdinalIgnoreCase))
            {
                smokeTest = true;
            }
            else if (string.Equals(args[i], "--smoke-out", StringComparison.OrdinalIgnoreCase) && i + 1 < args.Length)
            {
                smokeOut = args[++i];
            }
            else if (string.Equals(args[i], "--grab-screenshot", StringComparison.OrdinalIgnoreCase) && i + 1 < args.Length)
            {
                GrabScreenshotPath = args[++i];
            }
        }

        if (smokeTest)
        {
            var msg = $"KONONECT_AVALONIA_INSTALLER_SMOKE_OK version=3.4.0 os={Environment.OSVersion.Platform}";
            Console.WriteLine(msg);
            if (!string.IsNullOrWhiteSpace(smokeOut))
            {
                File.WriteAllText(smokeOut, msg + Environment.NewLine);
            }
            return 0;
        }

        BuildAvaloniaApp().StartWithClassicDesktopLifetime(args);
        return 0;
    }

    public static AppBuilder BuildAvaloniaApp() =>
        AppBuilder.Configure<App>()
            .UsePlatformDetect()
            .WithInterFont()
            .LogToTrace();
}
