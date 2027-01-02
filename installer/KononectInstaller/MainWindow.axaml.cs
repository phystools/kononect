using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.IO.Compression;
using System.Linq;
using System.Net.Http;
using System.Text;
using System.Threading.Tasks;
using Avalonia;
using Avalonia.Controls;
using Avalonia.Interactivity;
using Avalonia.Media.Imaging;
using Avalonia.Platform.Storage;
using Avalonia.Threading;

namespace KononectInstaller;

public partial class MainWindow : Window
{
    private const string RepoGitUrl = "https://github.com/phystools/kononect.git";
    private const string RepoZipUrl = "https://github.com/phystools/kononect/archive/refs/heads/main.zip";
    private const string StudioExeUrl = "https://github.com/phystools/kononect/releases/latest/download/KononectStudio-Windows-x64.exe";
    private const string RecorderExeUrl = "https://github.com/phystools/kononect/releases/latest/download/KononectRecorder-Windows-x64.exe";
    private const string PluginZipUrl = "https://github.com/phystools/kononectplugin/releases/download/v1.0.0/plugin_Kinect1473Turbo-v1.0.0-win-x64.zip";

    private readonly string? _grabScreenshotPath;
    private bool _installing;
    private string? _studioExePath;

    public MainWindow() : this(null) { }

    public MainWindow(string? grabScreenshotPath)
    {
        _grabScreenshotPath = grabScreenshotPath;
        InitializeComponent();

        var defaultDir = Path.Combine(
            Environment.GetFolderPath(Environment.SpecialFolder.UserProfile),
            "Kononect");
        TxtInstallDir.Text = defaultDir;

        Opened += async (_, _) =>
        {
            FitWindowToWorkingArea();
            await RunPreFlightScanAsync();
            if (!string.IsNullOrWhiteSpace(_grabScreenshotPath))
            {
                await Task.Delay(250);
                CaptureWindowPng(_grabScreenshotPath);
                Close();
            }
        };
    }

    private void FitWindowToWorkingArea()
    {
        try
        {
            var screen = Screens.ScreenFromWindow(this) ?? Screens.Primary;
            if (screen is null) return;
            double scale = Math.Max(1.0, screen.Scaling);
            var wa = screen.WorkingArea;
            double availW = wa.Width / scale;
            double availH = wa.Height / scale;

            double maxW = Math.Max(520.0, availW - 36.0);
            double maxH = Math.Max(400.0, availH - 36.0);
            if (MinWidth > maxW) MinWidth = maxW;
            if (MinHeight > maxH) MinHeight = maxH;

            double targetW = Math.Min(Math.Max(Width, MinWidth), maxW);
            double targetH = Math.Min(Math.Max(Height, MinHeight), maxH);
            Width = targetW;
            Height = targetH;

            int winPxW = (int)Math.Round(targetW * scale);
            int winPxH = (int)Math.Round(targetH * scale);
            int posX = wa.X + Math.Max(0, (wa.Width - winPxW) / 2);
            int posY = wa.Y + Math.Max(0, (wa.Height - winPxH) / 2);
            Position = new PixelPoint(posX, posY);
        }
        catch { }
    }

    private void CaptureWindowPng(string outPath)
    {
        var dir = Path.GetDirectoryName(outPath);
        if (!string.IsNullOrWhiteSpace(dir)) Directory.CreateDirectory(dir);
        var pxSize = new PixelSize(Math.Max(1, (int)Bounds.Width), Math.Max(1, (int)Bounds.Height));
        using var rtb = new RenderTargetBitmap(pxSize, new Vector(96, 96));
        rtb.Render(this);
        rtb.Save(outPath);
    }

    private void AppendLog(string line)
    {
        Dispatcher.UIThread.Post(() =>
        {
            TxtLog.Text = string.IsNullOrEmpty(TxtLog.Text) ? line : TxtLog.Text + Environment.NewLine + line;
            TxtLog.CaretIndex = TxtLog.Text?.Length ?? 0;
        });
    }

    private void SetStatus(string text, double? progress = null, bool indeterminate = false)
    {
        Dispatcher.UIThread.Post(() =>
        {
            TxtStepStatus.Text = text;
            ProgInstall.IsIndeterminate = indeterminate;
            if (progress.HasValue) ProgInstall.Value = progress.Value;
        });
    }

    private async Task RunPreFlightScanAsync()
    {
        TxtGpuStatus.Text = "GPU: Scanning...";
        TxtKinectStatus.Text = "Kinect USB: Scanning...";
        TxtToolsStatus.Text = "Python / Git: Scanning...";
        TxtAmethystStatus.Text = "Amethyst VR: Scanning...";

        var (gpu, kinect, tools, amethyst) = await Task.Run(() =>
        {
            var g = ProbeGpu();
            var k = ProbeKinectUsb();
            var t = ProbePythonAndGit();
            var a = FindAmethystPluginsDir() is string p ? $"Found ({Path.GetFileName(Path.GetDirectoryName(p))})" : "Not detected (optional)";
            return (g, k, t, a);
        });

        TxtGpuStatus.Text = $"GPU: {gpu}";
        TxtKinectStatus.Text = $"Kinect USB: {kinect}";
        TxtToolsStatus.Text = $"Tools: {tools}";
        TxtAmethystStatus.Text = $"Amethyst: {amethyst}";

        var installDir = TxtInstallDir.Text?.Trim() ?? "";
        var candStudio = Path.Combine(installDir, "tools", "KononectStudio-Windows-x64.exe");
        if (File.Exists(candStudio))
        {
            _studioExePath = candStudio;
            BtnLaunchStudio.IsEnabled = true;
        }
    }

    private static string RunQuickCapture(string fileName, string args, int timeoutMs = 4500)
    {
        try
        {
            using var p = new Process
            {
                StartInfo = new ProcessStartInfo
                {
                    FileName = fileName,
                    Arguments = args,
                    UseShellExecute = false,
                    RedirectStandardOutput = true,
                    RedirectStandardError = true,
                    CreateNoWindow = true
                }
            };
            p.Start();
            var output = p.StandardOutput.ReadToEnd();
            p.WaitForExit(timeoutMs);
            return output.Trim();
        }
        catch
        {
            return string.Empty;
        }
    }

    private const string ProbeGpuPowerShellScript =
        "$virtRe = '(?i)(parsec|virtual|indirect|basic display|basic render|iddsample|spacedesk|citrix|luminon|sunshine|displaylink|teamviewer|anydesk|meta virtual|oculus|hyper-v|vmware|qxl|rdp|mirror|remote display)'\n" +
        "$pciRe  = '(?i)^PCI\\\\VEN_(10DE|1002|8086|5143)'\n" +
        "$swPnp  = '(?i)^(ROOT|SWD)\\\\'\n" +
        "$all = @(Get-CimInstance Win32_VideoController -ErrorAction SilentlyContinue | Select-Object Name, PNPDeviceID, AdapterRAM, AdapterCompatibility, Status)\n" +
        "$real = @($all | Where-Object {\n" +
        "    $n = [string]$_.Name\n" +
        "    $p = [string]$_.PNPDeviceID\n" +
        "    $c = [string]$_.AdapterCompatibility\n" +
        "    $n -and ($p -notmatch $swPnp) -and ($n -notmatch $virtRe) -and ($c -notmatch $virtRe -or $p -match $pciRe)\n" +
        "})\n" +
        "$pci = @($real | Where-Object { ([string]$_.PNPDeviceID) -match $pciRe })\n" +
        "$pick = if ($pci.Count -gt 0) { $pci } else { $real }\n" +
        "$sorted = @($pick | Sort-Object -Property @(\n" +
        "    @{ Expression = { if ([string]$_.Status -eq 'OK') { 1 } else { 0 } }; Descending = $true },\n" +
        "    @{ Expression = {\n" +
        "        $n = [string]$_.Name\n" +
        "        $p = [string]$_.PNPDeviceID\n" +
        "        $vram = if ($null -ne $_.AdapterRAM) { [uint64]$_.AdapterRAM } else { [uint64]0 }\n" +
        "        if ($p -match '(?i)^PCI\\\\VEN_10DE') { 3 }\n" +
        "        elseif ($p -match '(?i)^PCI\\\\VEN_1002' -and $n -match '(?i)(RX\\s*\\d|Radeon\\s+PRO|Radeon\\s+VII|Radeon\\s+R[79]|Instinct|Fury|Vega\\s*(56|64))') { 3 }\n" +
        "        elseif ($p -match '(?i)^PCI\\\\VEN_8086' -and $n -match '(?i)\\bArc(?:\\(TM\\))?\\s+(?:Pro\\s+)?[AB]\\d{3}') { 3 }\n" +
        "        elseif ($p -match $pciRe -and $vram -ge 2147483648 -and $n -notmatch '(?i)(Radeon\\(TM\\)\\s+Graphics|UHD\\s+Graphics|Iris|HD\\s+Graphics)') { 2 }\n" +
        "        elseif ($p -match $pciRe) { 1 }\n" +
        "        else { 0 }\n" +
        "    }; Descending = $true },\n" +
        "    @{ Expression = { if ($null -ne $_.AdapterRAM) { [uint64]$_.AdapterRAM } else { [uint64]0 } }; Descending = $true },\n" +
        "    @{ Expression = { [string]$_.Name }; Descending = $false }\n" +
        "))\n" +
        "($sorted | ForEach-Object { ([string]$_.Name).Trim() } | Select-Object -Unique) -join ' + '";

    private static string ProbeGpu()
    {
        if (!OperatingSystem.IsWindows()) return Environment.OSVersion.Platform.ToString();
        var encoded = Convert.ToBase64String(Encoding.Unicode.GetBytes(ProbeGpuPowerShellScript));
        var raw = RunQuickCapture("powershell.exe", $"-NoProfile -EncodedCommand {encoded}");
        return string.IsNullOrWhiteSpace(raw) ? "Auto-detect at runtime" : raw;
    }

    private static string ProbeKinectUsb()
    {
        if (!OperatingSystem.IsWindows()) return "Check via libusb";
        var raw = RunQuickCapture(
            "powershell.exe",
            "-NoProfile -Command \"$d = Get-PnpDevice -PresentOnly -ErrorAction SilentlyContinue | Where-Object { $_.InstanceId -match 'VID_045E&PID_02(AE|B0|BF|BB|C3|AD|BE)' }; ($d | ForEach-Object { $_.InstanceId + '|' + $_.Service }) -join ';'\"");
        if (string.IsNullOrWhiteSpace(raw))
            return "Not connected (plug in 12V + USB)";
        bool hasCam = raw.Contains("PID_02AE", StringComparison.OrdinalIgnoreCase) || raw.Contains("PID_02BF", StringComparison.OrdinalIgnoreCase);
        bool hasMotor = raw.Contains("PID_02B0", StringComparison.OrdinalIgnoreCase);
        bool hasMicReady = raw.Contains("PID_02BB", StringComparison.OrdinalIgnoreCase) || raw.Contains("PID_02C3", StringComparison.OrdinalIgnoreCase);
        bool hasMicBoot = raw.Contains("PID_02AD", StringComparison.OrdinalIgnoreCase) || raw.Contains("PID_02BE", StringComparison.OrdinalIgnoreCase);
        string micTag = hasMicReady ? " + Mic READY" : (hasMicBoot ? " + Mic auto-boot" : "");
        if (!hasCam && hasMotor)
            return "Motor only! Plug in 12V wall brick";
        bool hasWinUsb = raw.Contains("WinUSB", StringComparison.OrdinalIgnoreCase) || raw.Contains("libusb", StringComparison.OrdinalIgnoreCase);
        return hasWinUsb ? $"Camera READY (WinUSB{micTag})" : $"Camera seen (bind WinUSB to Camera only in Zadig{micTag})";
    }

    private static string ProbePythonAndGit()
    {
        var pyVer = RunQuickCapture("py", "-3.12 -c \"import sys;print(f'{sys.version_info.major}.{sys.version_info.minor}')\"");
        if (string.IsNullOrWhiteSpace(pyVer))
            pyVer = RunQuickCapture("python", "-c \"import sys;print(f'{sys.version_info.major}.{sys.version_info.minor}')\"");
        var gitVer = RunQuickCapture("git", "--version");
        var pyTxt = string.IsNullOrWhiteSpace(pyVer) ? "Python missing (winget auto)" : $"Python {pyVer}";
        var gitTxt = string.IsNullOrWhiteSpace(gitVer) ? "Git: zip fallback" : "Git OK";
        return $"{pyTxt} | {gitTxt}";
    }

    private static string? FindAmethystPluginsDir()
    {
        var local = Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData);
        var roaming = Environment.GetFolderPath(Environment.SpecialFolder.ApplicationData);
        var prog = Environment.GetFolderPath(Environment.SpecialFolder.ProgramFiles);
        var candidates = new List<string>
        {
            Path.Combine(local, "Amethyst", "Plugins"),
            Path.Combine(roaming, "Amethyst", "Plugins"),
            Path.Combine(prog, "Amethyst", "Plugins"),
        };
        var pkgRoot = Path.Combine(local, "Packages");
        if (Directory.Exists(pkgRoot))
        {
            try
            {
                foreach (var d in Directory.GetDirectories(pkgRoot, "*Amethyst*"))
                    candidates.Add(Path.Combine(d, "LocalState", "Plugins"));
            }
            catch { }
        }
        return candidates.FirstOrDefault(Directory.Exists);
    }

    private async void OnRescanClick(object? sender, RoutedEventArgs e)
    {
        await RunPreFlightScanAsync();
    }

    private void OnOpenZadigClick(object? sender, RoutedEventArgs e)
    {
        OpenUrl("https://zadig.akeo.ie/");
    }

    private void OnOpenFolderClick(object? sender, RoutedEventArgs e)
    {
        var dir = TxtInstallDir.Text?.Trim();
        if (string.IsNullOrWhiteSpace(dir)) return;
        Directory.CreateDirectory(dir);
        Process.Start(new ProcessStartInfo { FileName = dir, UseShellExecute = true });
    }

    private void OnLaunchStudioClick(object? sender, RoutedEventArgs e)
    {
        if (!string.IsNullOrWhiteSpace(_studioExePath) && File.Exists(_studioExePath))
        {
            Process.Start(new ProcessStartInfo { FileName = _studioExePath, UseShellExecute = true });
        }
    }

    private async void OnBrowseDirClick(object? sender, RoutedEventArgs e)
    {
        var folders = await StorageProvider.OpenFolderPickerAsync(new FolderPickerOpenOptions
        {
            Title = "Choose Kononect Install Folder",
            AllowMultiple = false
        });
        if (folders.Count > 0)
        {
            var path = folders[0].TryGetLocalPath();
            if (!string.IsNullOrWhiteSpace(path)) TxtInstallDir.Text = path;
        }
    }

    private async void OnInstallClick(object? sender, RoutedEventArgs e)
    {
        if (_installing) return;
        _installing = true;
        BtnInstall.IsEnabled = false;
        BtnRescan.IsEnabled = false;
        TxtLog.Text = "";

        var installDir = (TxtInstallDir.Text ?? "").Trim();
        if (string.IsNullOrWhiteSpace(installDir))
            installDir = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), "Kononect");

        bool doSdk = ChkSdkModels.IsChecked == true;
        bool doPlugin = ChkAmethystPlugin.IsChecked == true;
        bool doTools = ChkDesktopTools.IsChecked == true;
        bool doFlash = ChkFlashFirmware.IsChecked == true;
        string preset = (CmbPreset.SelectedItem as ComboBoxItem)?.Content?.ToString() ?? "balanced";

        try
        {
            Directory.CreateDirectory(installDir);
            AppendLog($"=== Kononect v4.3.0 Avalonia One-Click Installer -> {installDir} ===");

            // Step 1: Download standalone Fluent UI Desktop Apps (Kononect Studio + Data Collector)
            if (doTools)
            {
                SetStatus("Downloading Kononect Studio & Data Collector...", 15);
                var toolsDir = Path.Combine(installDir, "tools");
                Directory.CreateDirectory(toolsDir);
                using var http = new HttpClient { Timeout = TimeSpan.FromMinutes(10) };
                http.DefaultRequestHeaders.UserAgent.ParseAdd("KononectInstaller/4.3.0");

                var studioPath = Path.Combine(toolsDir, "KononectStudio-Windows-x64.exe");
                var recPath = Path.Combine(toolsDir, "KononectRecorder-Windows-x64.exe");

                AppendLog("[1/4] Downloading Kononect Studio (Windows 11 Fluent UI)...");
                await DownloadFileAsync(http, StudioExeUrl, studioPath);
                _studioExePath = studioPath;
                Dispatcher.UIThread.Post(() => BtnLaunchStudio.IsEnabled = true);
                AppendLog($"  [+] Saved {studioPath}");

                AppendLog("[1/4] Downloading Kononect Data Collector (Fluent UI)...");
                await DownloadFileAsync(http, RecorderExeUrl, recPath);
                AppendLog($"  [+] Saved {recPath}");

                CreateDesktopShortcut("Kononect Studio", studioPath, "Kononect SDK Previewer & 3D Point Cloud Inspector");
                CreateDesktopShortcut("Kononect Data Collector", recPath, "Kononect Raw RGB-D Recorder & Clip Previewer");
                AppendLog("  [+] Created Desktop shortcuts for Kononect Studio & Kononect Data Collector!");
            }

            // Step 2: Clone or Download Kononect Repository + Run install.ps1
            if (doSdk || doFlash)
            {
                SetStatus("Fetching Kononect SDK repository...", 35, indeterminate: true);
                var installPs1 = Path.Combine(installDir, "install.ps1");
                if (!File.Exists(installPs1))
                {
                    var hasGit = !string.IsNullOrWhiteSpace(RunQuickCapture("git", "--version"));
                    if (hasGit && SdkFetcher.BelongsToAnotherProject(installDir, RunQuickCapture("git", $"-C \"{installDir}\" config remote.origin.url")))
                        throw new InvalidOperationException($"{installDir} is a checkout of another project. Please choose another folder.");
                    bool fetched = false;
                    if (hasGit)
                    {
                        AppendLog($"[2/4] Fetching {RepoGitUrl} ...");
                        int rcGit = await SdkFetcher.FetchAsync(installDir, RepoGitUrl, args => RunStreamingProcessAsync("git", args));
                        fetched = rcGit == 0 && File.Exists(installPs1);
                        if (!fetched) AppendLog($"  [*] git did not work (exit code {rcGit}), trying the source archive instead.");
                    }
                    if (!fetched)
                    {
                        AppendLog($"[2/4] Downloading source archive {RepoZipUrl} ...");
                        using var http = new HttpClient { Timeout = TimeSpan.FromMinutes(5) };
                        http.DefaultRequestHeaders.UserAgent.ParseAdd("KononectInstaller/4.3.0");
                        var tmpZip = Path.Combine(Path.GetTempPath(), "kononect_main.zip");
                        var tmpDir = Path.Combine(Path.GetTempPath(), "kononect_main_extract");
                        await DownloadFileAsync(http, RepoZipUrl, tmpZip);
                        if (Directory.Exists(tmpDir)) Directory.Delete(tmpDir, true);
                        ZipFile.ExtractToDirectory(tmpZip, tmpDir);
                        CopyDirectory(Path.Combine(tmpDir, "kononect-main"), installDir);
                    }
                }
                else
                {
                    AppendLog("[2/4] Existing Kononect install found -> updating to latest v4.3.0...");
                    var hasGit = !string.IsNullOrWhiteSpace(RunQuickCapture("git", "--version"));
                    if (hasGit && Directory.Exists(Path.Combine(installDir, ".git")))
                    {
                        int rcPull = await RunStreamingProcessAsync("git", $"-C \"{installDir}\" pull --ff-only");
                        if (rcPull != 0)
                            AppendLog("  [*] git pull skipped (local modifications or offline) — keeping current checkout.");
                    }
                    else
                    {
                        try
                        {
                            using var http = new HttpClient { Timeout = TimeSpan.FromMinutes(5) };
                            http.DefaultRequestHeaders.UserAgent.ParseAdd("KononectInstaller/4.3.0");
                            var tmpZip = Path.Combine(Path.GetTempPath(), "kononect_main.zip");
                            var tmpDir = Path.Combine(Path.GetTempPath(), "kononect_main_extract");
                            await DownloadFileAsync(http, RepoZipUrl, tmpZip);
                            if (Directory.Exists(tmpDir)) Directory.Delete(tmpDir, true);
                            ZipFile.ExtractToDirectory(tmpZip, tmpDir);
                            CopyDirectory(Path.Combine(tmpDir, "kononect-main"), installDir);
                            AppendLog("  [+] Refreshed Kononect source files in-place (preserved .venv & models).");
                        }
                        catch (Exception exUpd)
                        {
                            AppendLog($"  [*] Online source refresh skipped ({exUpd.Message}) — continuing with local files.");
                        }
                    }
                }

                // Ensure Python exists (auto-install via winget if missing on Windows)
                var pyCheck = ProbePythonAndGit();
                if (pyCheck.Contains("missing", StringComparison.OrdinalIgnoreCase) && OperatingSystem.IsWindows())
                {
                    AppendLog("[2/4] Python 3.10-3.13 not detected — installing Python 3.12 via winget...");
                    await RunStreamingProcessAsync("winget", "install -e --id Python.Python.3.12 --accept-source-agreements --accept-package-agreements");
                }

                SetStatus("Installing Python SDK, GPU backend & FP16 models...", 60, indeterminate: true);
                var flags = new List<string> { "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", $"\"{installPs1}\"", "-Preset", preset, "-NonInteractive" };
                if (!doSdk) flags.Add("-SkipModels");
                if (doFlash) flags.Add("-FlashFirmware"); else flags.Add("-SkipFirmware");
                if (doPlugin) flags.Add("-InstallPlugin"); else flags.Add("-SkipPlugin");

                AppendLog($"[3/4] Running install.ps1 ({preset})...");
                int rcPs = await RunStreamingProcessAsync("powershell.exe", string.Join(" ", flags));
                if (rcPs != 0) throw new InvalidOperationException($"install.ps1 returned exit code {rcPs}");
            }
            else if (doPlugin)
            {
                // Standalone Amethyst Plugin install even if SDK was unchecked
                SetStatus("Installing Amethyst VR plugin...", 75);
                var plugRoot = FindAmethystPluginsDir();
                if (plugRoot is null)
                {
                    AppendLog("[!] Amethyst Plugins folder not detected — install Amethyst first or download plugin from https://github.com/phystools/kononectplugin");
                }
                else
                {
                    using var http = new HttpClient { Timeout = TimeSpan.FromMinutes(3) };
                    http.DefaultRequestHeaders.UserAgent.ParseAdd("KononectInstaller/4.3.0");
                    var tmpZip = Path.Combine(Path.GetTempPath(), "plugin_Kinect1473Turbo.zip");
                    await DownloadFileAsync(http, PluginZipUrl, tmpZip);
                    var target = Path.Combine(plugRoot, "plugin_Kinect1473Turbo");
                    Directory.CreateDirectory(target);
                    ZipFile.ExtractToDirectory(tmpZip, target, overwriteFiles: true);
                    AppendLog($"[+] Installed Amethyst VR plugin -> {target}");
                }
            }

            SetStatus("Installation Complete!", 100, indeterminate: false);
            AppendLog("=== SUCCESS! Kononect installation is complete. ===");
            await RunPreFlightScanAsync();
        }
        catch (Exception ex)
        {
            SetStatus("Install failed — check log", 0, indeterminate: false);
            AppendLog($"[ERROR] {ex.Message}");
        }
        finally
        {
            _installing = false;
            BtnInstall.IsEnabled = true;
            BtnRescan.IsEnabled = true;
        }
    }

    private async Task<int> RunStreamingProcessAsync(string fileName, string arguments)
    {
        var psi = new ProcessStartInfo
        {
            FileName = fileName,
            Arguments = arguments,
            UseShellExecute = false,
            RedirectStandardInput = true,
            RedirectStandardOutput = true,
            RedirectStandardError = true,
            CreateNoWindow = true,
            StandardOutputEncoding = Encoding.UTF8,
            StandardErrorEncoding = Encoding.UTF8
        };
        psi.Environment["PYTHONUNBUFFERED"] = "1";
        using var proc = new Process
        {
            StartInfo = psi,
            EnableRaisingEvents = true
        };
        proc.OutputDataReceived += (_, e) => { if (e.Data is not null) AppendLog(e.Data); };
        proc.ErrorDataReceived += (_, e) => { if (e.Data is not null) AppendLog(e.Data); };
        proc.Start();
        try { proc.StandardInput.Close(); } catch { }
        proc.BeginOutputReadLine();
        proc.BeginErrorReadLine();
        await proc.WaitForExitAsync();
        return proc.ExitCode;
    }

    private static async Task DownloadFileAsync(HttpClient http, string url, string destPath)
    {
        using var resp = await http.GetAsync(url, HttpCompletionOption.ResponseHeadersRead);
        resp.EnsureSuccessStatusCode();
        await using var src = await resp.Content.ReadAsStreamAsync();
        await using var dst = File.Create(destPath);
        await src.CopyToAsync(dst);
    }

    private static void CreateDesktopShortcut(string name, string targetExe, string description)
    {
        if (!OperatingSystem.IsWindows()) return;
        try
        {
            var desk = Environment.GetFolderPath(Environment.SpecialFolder.DesktopDirectory);
            var lnk = Path.Combine(desk, $"{name}.lnk").Replace("'", "''");
            var tgt = targetExe.Replace("'", "''");
            var wd = (Path.GetDirectoryName(targetExe) ?? "").Replace("'", "''");
            var desc = description.Replace("'", "''");
            var ps = $"$s=(New-Object -ComObject WScript.Shell).CreateShortcut('{lnk}');$s.TargetPath='{tgt}';$s.WorkingDirectory='{wd}';$s.Description='{desc}';$s.Save()";
            RunQuickCapture("powershell.exe", $"-NoProfile -Command \"{ps}\"");
        }
        catch { }
    }

    private static void CopyDirectory(string sourceDir, string destDir)
    {
        Directory.CreateDirectory(destDir);
        foreach (var file in Directory.GetFiles(sourceDir))
            File.Copy(file, Path.Combine(destDir, Path.GetFileName(file)), overwrite: true);
        foreach (var dir in Directory.GetDirectories(sourceDir))
            CopyDirectory(dir, Path.Combine(destDir, Path.GetFileName(dir)));
    }

    private static void OpenUrl(string url)
    {
        try
        {
            Process.Start(new ProcessStartInfo { FileName = url, UseShellExecute = true });
        }
        catch { }
    }
}
