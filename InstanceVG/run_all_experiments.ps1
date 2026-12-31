param(
    [int[]]$Seeds = @(42),
    [switch]$SkipSmoke,
    [string]$ImageDir
)

$ErrorActionPreference = 'Stop'
$Project = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location -LiteralPath $Project
$LogDir = Join-Path $Project 'logs'
New-Item -ItemType Directory -Path $LogDir -Force | Out-Null
$LogPath = Join-Path $LogDir ("run_all_experiments_{0}.log" -f (Get-Date -Format 'yyyyMMdd_HHmmss'))
Start-Transcript -Path $LogPath -Force | Out-Null

function Invoke-Checked {
    param([string]$Label, [string]$Executable, [string[]]$Arguments)
    Write-Host "[$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')] START $Label"
    & $Executable @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "$Label failed with exit code $LASTEXITCODE. See $LogPath"
    }
    Write-Host "[$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')] DONE $Label"
}

try {
    $Python = $null
    foreach ($candidate in @('python.exe', 'py.exe')) {
        $cmd = Get-Command $candidate -ErrorAction SilentlyContinue
        if ($cmd) { $Python = $cmd.Source; break }
    }
    if (-not $Python) {
        foreach ($key in @(
            'HKCU:\Software\Python\PythonCore',
            'HKLM:\Software\Python\PythonCore',
            'HKLM:\Software\WOW6432Node\Python\PythonCore'
        )) {
            if (-not (Test-Path $key)) { continue }
            foreach ($version in Get-ChildItem $key -ErrorAction SilentlyContinue) {
                $install = Get-ItemProperty (Join-Path $version.PSPath 'InstallPath') -ErrorAction SilentlyContinue
                if ($install.ExecutablePath -and (Test-Path -LiteralPath $install.ExecutablePath)) {
                    $Python = $install.ExecutablePath
                    break
                }
            }
            if ($Python) { break }
        }
    }
    if (-not $Python) { throw 'No runnable Python interpreter found in PATH or standard PythonCore registry entries.' }

    if (-not $ImageDir) {
        if (Test-Path -LiteralPath '/content/InstanceVG_data/train2014') {
            $ImageDir = '/content/InstanceVG_data/train2014'
        } elseif (Test-Path -LiteralPath '..\train2014-001\train2014') {
            $ImageDir = '..\train2014-001\train2014'
        } else {
            throw 'COCO images not found. Set -ImageDir to the extracted train2014 directory.'
        }
    }

    $VenvPython = Join-Path $Project '.venv\Scripts\python.exe'
    if (-not (Test-Path -LiteralPath $VenvPython)) {
        Invoke-Checked 'Create project virtual environment' $Python @('-m', 'venv', '.venv')
    }
    $VenvPython = (Resolve-Path -LiteralPath $VenvPython).Path
    Invoke-Checked 'Install hybrid dependencies' $VenvPython @('-m', 'pip', 'install', '-r', 'requirements-hybrid.txt')

    Invoke-Checked 'Check torch, CUDA and memory' $VenvPython @('-c', "import torch,psutil; print('torch',torch.__version__,'cuda',torch.cuda.is_available(),'gpus',torch.cuda.device_count()); print('RAM total/available GB',round(psutil.virtual_memory().total/2**30,2),round(psutil.virtual_memory().available/2**30,2))")
    foreach ($path in @('data\processed\refcoco_records.json', 'data\annotations\instances.json', $ImageDir)) {
        if (-not (Test-Path -LiteralPath $path)) { throw "Required dataset path missing: $path" }
    }

    Invoke-Checked 'Validate annotations and images' $VenvPython @('-m', 'src.hybrid.candidate_run', 'preprocess', '--images', $ImageDir)
    if (-not $SkipSmoke) {
        Invoke-Checked 'Smoke test all ten configurations' $VenvPython @('-m', 'src.hybrid.candidate_run', 'smoke', '--images', $ImageDir, '--workers', '0', '--output', 'results\candidate_smoke')
    }
    $allArgs = @('-m', 'src.hybrid.candidate_run', 'all', '--images', $ImageDir, '--workers', '0', '--variance', '0.95', '--seeds') + @($Seeds | ForEach-Object { "$($_)" })
    Invoke-Checked 'Train and evaluate candidate configurations' $VenvPython $allArgs
    Invoke-Checked 'Generate tables, workbook, plots and report' $VenvPython @('-m', 'src.hybrid.candidate_run', 'compare')
    Write-Host "Completed. Logs: $LogPath"
} catch {
    Write-Error $_
    Write-Host "Pipeline stopped. Checkpoint files and completed result records are retained. Log: $LogPath"
    exit 1
} finally {
    Stop-Transcript | Out-Null
}
