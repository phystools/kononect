param(
    [ValidateSet("balanced", "mocap", "v4_core", "all")]
    [string]$Preset = "balanced",
    [ValidateSet("auto", "cuda", "directml", "openvino", "cpu")]
    [string]$Gpu = "auto",
    [switch]$Headless,
    [switch]$Dev,
    [switch]$SkipModels,
    [switch]$SkipFirmware,
    [switch]$SkipPlugin,
    [switch]$NonInteractive,
    [switch]$FlashFirmware,
    [switch]$InstallPlugin
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$VenvDir = Join-Path $Root ".venv"
$VenvPy = Join-Path $VenvDir "Scripts\python.exe"
$PluginZipUrl = "https://github.com/phystools/kononectplugin/releases/download/v1.0.0/plugin_Kinect1473Turbo-v1.0.0-win-x64.zip"

Write-Host "========================================================================" -ForegroundColor Cyan
Write-Host "  KONONECT v4.3.1 — One-Click Auto-Installer (129 Hz Kinect SDK + Auto Multi-GPU)" -ForegroundColor Cyan
Write-Host "  https://github.com/phystools/kononect" -ForegroundColor DarkCyan
Write-Host "========================================================================" -ForegroundColor Cyan

# Helper: Enumerate physical PCI GPUs (excludes Parsec / Virtual Desktop / indirect / software display adapters)
function Get-KononectPhysicalGpus {
    param([object[]]$Adapters = $null)
    $virtRe = '(?i)(parsec|virtual|indirect|basic display|basic render|iddsample|spacedesk|citrix|luminon|sunshine|displaylink|teamviewer|anydesk|meta virtual|oculus|hyper-v|vmware|qxl|rdp|mirror|remote display)'
    $pciRe  = '(?i)^PCI\\VEN_(10DE|1002|8086|5143)'
    $swPnp  = '(?i)^(ROOT|SWD)\\'
    $all = if ($null -ne $Adapters) {
        @($Adapters)
    } else {
        @(Get-CimInstance Win32_VideoController -ErrorAction SilentlyContinue | Select-Object Name, PNPDeviceID, AdapterRAM, AdapterCompatibility, Status)
    }
    $real = @($all | Where-Object {
        $n = [string]$_.Name
        $p = [string]$_.PNPDeviceID
        $c = [string]$_.AdapterCompatibility
        $n -and ($p -notmatch $swPnp) -and ($n -notmatch $virtRe) -and ($c -notmatch $virtRe -or $p -match $pciRe)
    })
    $pci = @($real | Where-Object { ([string]$_.PNPDeviceID) -match $pciRe })
    $pick = if ($pci.Count -gt 0) { $pci } else { $real }
    $sorted = @($pick | Sort-Object -Property @(
        @{ Expression = { if ([string]$_.Status -eq 'OK') { 1 } else { 0 } }; Descending = $true },
        @{ Expression = {
            $n = [string]$_.Name
            $p = [string]$_.PNPDeviceID
            $vram = if ($null -ne $_.AdapterRAM) { [uint64]$_.AdapterRAM } else { [uint64]0 }
            if ($p -match '(?i)^PCI\\VEN_10DE') { 3 }
            elseif ($p -match '(?i)^PCI\\VEN_1002' -and $n -match '(?i)(RX\s*\d|Radeon\s+PRO|Radeon\s+VII|Radeon\s+R[79]|Instinct|Fury|Vega\s*(56|64))') { 3 }
            elseif ($p -match '(?i)^PCI\\VEN_8086' -and $n -match '(?i)\bArc(?:\(TM\))?\s+(?:Pro\s+)?[AB]\d{3}') { 3 }
            elseif ($p -match $pciRe -and $vram -ge 2147483648 -and $n -notmatch '(?i)(Radeon\(TM\)\s+Graphics|UHD\s+Graphics|Iris|HD\s+Graphics)') { 2 }
            elseif ($p -match $pciRe) { 1 }
            else { 0 }
        }; Descending = $true },
        @{ Expression = { if ($null -ne $_.AdapterRAM) { [uint64]$_.AdapterRAM } else { [uint64]0 } }; Descending = $true },
        @{ Expression = { [string]$_.Name }; Descending = $false }
    ))
    $ignoredCount = [Math]::Max(0, $all.Count - $real.Count)
    return [pscustomobject]@{
        Adapters     = $sorted
        Names        = @($sorted | ForEach-Object { ([string]$_.Name).Trim() } | Select-Object -Unique)
        IgnoredCount = $ignoredCount
        HasNvidia    = (@($sorted | Where-Object { ([string]$_.PNPDeviceID) -match '(?i)^PCI\\VEN_10DE' }).Count -gt 0)
    }
}

# 1. Locate Python 3.10 - 3.12
function Find-Python {
    foreach ($cand in @(
        @("py", "-3.12"),
        @("py", "-3.11"),
        @("py", "-3.10"),
        @("python", "")
    )) {
        try {
            $cmd = $cand[0]
            $arg = $cand[1]
            if (-not (Get-Command $cmd -ErrorAction SilentlyContinue)) { continue }
            $ver = if ($arg) { & $cmd $arg -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')" 2>$null } else { & $cmd -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')" 2>$null }
            if ($ver -match "^3\.(10|11|12|13)$") {
                return $cand
            }
        } catch {}
    }
    return $null
}

$PyCmd = Find-Python
if ($null -eq $PyCmd) {
    Write-Host "[!] Python 3.10 - 3.13 not found on PATH -> auto-installing Python 3.12 via winget..." -ForegroundColor Yellow
    if (Get-Command winget -ErrorAction SilentlyContinue) {
        & winget install -e --id Python.Python.3.12 --accept-source-agreements --accept-package-agreements
        # Refresh PATH from Machine + User registry so Python is immediately usable in this shell
        $env:Path = [System.Environment]::GetEnvironmentVariable("Path", "Machine") + ";" + [System.Environment]::GetEnvironmentVariable("Path", "User")
        $PyCmd = Find-Python
    }
    if ($null -eq $PyCmd) {
        Write-Host "[!] Automatic Python install did not expose python on PATH yet." -ForegroundColor Red
        Write-Host "    Please restart this terminal (or install Python 3.12 from https://www.python.org/downloads/) and re-run install.bat." -ForegroundColor Yellow
        exit 1
    }
}
Write-Host "[1/5] Using Python ($($PyCmd -join ' '))" -ForegroundColor Green

# 2. Create virtual environment & auto-install hardware-aware runtime + Studio dependencies
if (-not (Test-Path $VenvPy)) {
    Write-Host "[2/5] Creating isolated Python virtual environment (.venv)..." -ForegroundColor Cyan
    if ($PyCmd[1]) { & $PyCmd[0] $PyCmd[1] -m venv $VenvDir } else { & $PyCmd[0] -m venv $VenvDir }
    if ($LASTEXITCODE -ne 0) { throw "Failed to create .venv" }
} else {
    Write-Host "[2/5] Existing .venv detected -> verifying & upgrading dependencies..." -ForegroundColor Green
}

$autoArgs = @((Join-Path $Root "install_deps.py"), "--gpu", $Gpu, "--models", "none")
if ($Headless) { $autoArgs += "--headless" }
if ($Dev) { $autoArgs += "--dev" }
& $VenvPy @autoArgs
if ($LASTEXITCODE -ne 0) { throw "Kononect dependency auto-installer failed (exit $LASTEXITCODE)" }
$GpuProbe = Get-KononectPhysicalGpus
if ($GpuProbe.Names.Count -gt 0) {
    Write-Host ("  [Physical GPU]    " + ($GpuProbe.Names -join " + ")) -ForegroundColor Green
    if ($GpuProbe.IgnoredCount -gt 0) {
        Write-Host ("  [Physical GPU]    Ignored $($GpuProbe.IgnoredCount) virtual/software display adapter(s)") -ForegroundColor DarkGray
    }
    if ($GpuProbe.HasNvidia) {
        Write-Host "  [NVIDIA Hint]     Physical NVIDIA GPU detected -> virtual displays skipped; CUDA 12/cuDNN 9 auto-uses onnxruntime-gpu, otherwise DirectML." -ForegroundColor DarkCyan
    }
}
& $VenvPy -c "import kononect; print('  [GPU Auto-Detect]', kononect.detect_gpu_profile().summary())"

# 3. Download verified FP16 ONNX tracking models from GitHub Releases
if (-not $SkipModels) {
    Write-Host ""
    Write-Host "[3/5] Downloading verified FP16 ONNX tracking models (preset: $Preset)..." -ForegroundColor Cyan
    & $VenvPy (Join-Path $Root "download_models.py") --preset $Preset --models-dir (Join-Path $Root "models")
    if ($LASTEXITCODE -ne 0) {
        Write-Host "[!] Model download returned an error — you can re-run: .venv\Scripts\python.exe download_models.py --preset $Preset" -ForegroundColor Yellow
    }
} else {
    Write-Host "[3/5] Skipping model download (-SkipModels)" -ForegroundColor Yellow
}

# 4. Kinect Hardware & Firmware Compatibility Check (+ Optional Safe Bank B Flash OR Unsupported Model Grabber!)
if (-not $SkipFirmware) {
    Write-Host ""
    Write-Host "[4/5] Checking connected Kinect hardware, WinUSB driver & firmware status..." -ForegroundColor Cyan
    & $VenvPy (Join-Path $Root "firmware\grab_kinect_firmware.py") --check-only
    $fwCode = $LASTEXITCODE
    if ($fwCode -eq 1) {
        Write-Host ""
        Write-Host "[*] Kinect not yet accessible over WinUSB (or not plugged in)." -ForegroundColor Yellow
        if (-not $NonInteractive) {
            $openZadig = Read-Host "    Open Zadig website (https://zadig.akeo.ie/) to bind WinUSB to 'Xbox NUI Camera'? [y/N]"
            if ($openZadig.Trim().ToLower() -eq "y") { Start-Process "https://zadig.akeo.ie/" }
        }
    } elseif ($fwCode -eq 2) {
        Write-Host ""
        Write-Host "[!] Unsupported Kinect model / firmware revision detected!" -ForegroundColor Yellow
        if (-not $NonInteractive) {
            $grab = Read-Host "    Run the read-only Universal Firmware Grabber now to generate a support bundle for GitHub? [Y/n]"
            if ($grab.Trim().ToLower() -ne "n") {
                $mdl = Read-Host "    Enter 4-digit model number on bottom of your Kinect (e.g. 1414, 1517, or Enter to skip)"
                if ($mdl.Trim() -ne "") {
                    & $VenvPy (Join-Path $Root "firmware\grab_kinect_firmware.py") --out-dir (Join-Path $Root "firmware_dumps") --model-label $mdl.Trim()
                } else {
                    & $VenvPy (Join-Path $Root "firmware\grab_kinect_firmware.py") --out-dir (Join-Path $Root "firmware_dumps")
                }
            }
        }
    } elseif ($fwCode -eq 0) {
        Write-Host ""
        $shouldFlash = $false
        if ($FlashFirmware) {
            $shouldFlash = $true
        } elseif (-not $NonInteractive) {
            $doFlash = Read-Host "[?] Upgrade Kinect 1414/1473 Bank B to 129 Hz bulk_3072_v4_multisync (multi-Kinect sync ready, with automatic 1 MiB backup)? [y/N]"
            $shouldFlash = ($doFlash.Trim().ToLower() -eq "y")
        }
        if ($shouldFlash) {
            $flashArgs = @(
                (Join-Path $Root "firmware\kononect_flasher.py"),
                "--install",
                "--backup-dir",
                (Join-Path $Root "firmware_backups")
            )
            if ($NonInteractive) {
                $flashArgs += "--yes"
            }
            & $VenvPy @flashArgs
            if ($LASTEXITCODE -ne 0) { throw "Kinect firmware flasher failed (exit $LASTEXITCODE)" }
        }
    }
} else {
    Write-Host "[4/5] Skipping firmware check (-SkipFirmware)" -ForegroundColor Yellow
}

# 5. Optional One-Click Amethyst Plugin Install (phystools/kononectplugin)
if (-not $SkipPlugin) {
    Write-Host ""
    Write-Host "[5/5] Checking for Amethyst installation..." -ForegroundColor Cyan
    $AmethystPlugins = $null
    $amCandidates = @(
        (Join-Path $env:LOCALAPPDATA "Amethyst\Plugins"),
        (Join-Path $env:APPDATA "Amethyst\Plugins"),
        (Join-Path $env:ProgramFiles "Amethyst\Plugins")
    )
    $pkgRoot = Join-Path $env:LOCALAPPDATA "Packages"
    if (Test-Path $pkgRoot) {
        Get-ChildItem -Path $pkgRoot -Filter "*Amethyst*" -Directory -ErrorAction SilentlyContinue | ForEach-Object {
            $amCandidates += (Join-Path $_.FullName "LocalState\Plugins")
        }
    }
    foreach ($cand in $amCandidates) {
        if (Test-Path $cand) { $AmethystPlugins = $cand; break }
    }
    if ($null -ne $AmethystPlugins) {
        $doPlug = $InstallPlugin -or $NonInteractive
        if (-not $doPlug) {
            $instPlug = Read-Host "    Found Amethyst at '$AmethystPlugins'. Install plugin_Kinect1473Turbo now? [Y/n]"
            $doPlug = ($instPlug.Trim().ToLower() -ne "n")
        }
        if ($doPlug) {
            $Target = Join-Path $AmethystPlugins "plugin_Kinect1473Turbo"
            New-Item -ItemType Directory -Path $Target -Force | Out-Null
            $TmpZip = Join-Path $env:TEMP "plugin_Kinect1473Turbo-v1.0.0-win-x64.zip"
            Invoke-WebRequest -Uri $PluginZipUrl -OutFile $TmpZip -UseBasicParsing
            Expand-Archive -Path $TmpZip -DestinationPath $Target -Force
            Remove-Item $TmpZip -Force -ErrorAction SilentlyContinue
            Write-Host "    [+] Installed plugin_Kinect1473Turbo into $Target!" -ForegroundColor Green
        }
    } else {
        Write-Host "    [*] Amethyst not detected in default location — you can install the plugin anytime from:" -ForegroundColor DarkGray
        Write-Host "        https://github.com/phystools/kononectplugin" -ForegroundColor White
    }
}

Write-Host ""
Write-Host "[*] Precompiling native JIT binaries & GPU kernels so live tracking launches with zero compile stalls..." -ForegroundColor Cyan
& $VenvPy (Join-Path $Root "kinect_120hz_tracker.py") --precompile-only
if ($LASTEXITCODE -ne 0) {
    Write-Host "[*] Precompile step skipped (will complete automatically on first launch)." -ForegroundColor DarkGray
}

# Tell the Amethyst plugin where this SDK is, so that it can start the tracker
Push-Location $Root
& $VenvPy -m kononect.headless --register
Pop-Location

Write-Host ""
Write-Host "========================================================================" -ForegroundColor Green
Write-Host "  KONONECT v4.3.1 INSTALLATION COMPLETE!" -ForegroundColor Green
Write-Host "  - Double-click launch_studio.bat    -> Kononect Studio (2x2 Quad View, 3D Cloud & Skeleton)" -ForegroundColor White
Write-Host "  - Double-click launch_amethyst.bat  -> Ultra-low-overhead 120 Hz VR FBT daemon" -ForegroundColor White
Write-Host "  - Double-click launch_viewer.bat    -> Live 120 Hz 2D+3D Mocap Visualizer" -ForegroundColor White
Write-Host "  - Double-click grab_firmware.bat    -> Dump unsupported Kinect models for GitHub support" -ForegroundColor White
Write-Host "========================================================================" -ForegroundColor Green
