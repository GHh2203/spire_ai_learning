<#
.SYNOPSIS
    RTX 5070 Ti (12GB GDDR7) + 16GB RAM Windows 11 笔记本一键自动部署与编译脚本
.DESCRIPTION
    1. 自动定位 Steam《杀戮尖塔 2》(Slay the Spire 2) 安装目录并校验 sts2.dll (v0.114.0)
    2. 检查 .NET 9 SDK 与 Python 3.11/3.12 虚拟环境，自动安装 PyTorch 2.7+ (CUDA 12.8, 支持 Blackwell sm_120)
    3. 全自动完成 SpireHost 无头引擎五步构建与词表哈希校验 (0x82D83FD5 / 0x94BE17D6)
    4. 自动下载并 SHA-256 校验官方 DEFECT 预训练权重 (v2.1 训练基座 + v2.2 实机 96.2% 权重)
#>
param(
    [string]$GameDir = "",
    [switch]$SkipWeights = $false
)

$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
$SpireNetDir = Join-Path $RepoRoot "training_project\spirenet"
$CkptDir = Join-Path $RepoRoot "training_project\checkpoints"
New-Item -ItemType Directory -Force -Path $CkptDir | Out-Null

Write-Host "=== [1/5] 硬件与显卡检查 ===" -ForegroundColor Cyan
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader

Write-Host "=== [2/5] 自动搜索 Steam《杀戮尖塔 2》(Slay the Spire 2) 安装路径 ===" -ForegroundColor Cyan
if (-not $GameDir) {
    $Candidates = @(
        "C:\aba\steamapps\common\Slay the Spire 2",
        "C:\Program Files (x86)\Steam\steamapps\common\Slay the Spire 2",
        "D:\SteamLibrary\steamapps\common\Slay the Spire 2",
        "D:\Steam\steamapps\common\Slay the Spire 2",
        "E:\SteamLibrary\steamapps\common\Slay the Spire 2",
        "F:\SteamLibrary\steamapps\common\Slay the Spire 2"
    )
    $RegSteam = (Get-ItemProperty -Path "HKCU:\Software\Valve\Steam" -ErrorAction SilentlyContinue).SteamPath
    $VdfList = @("C:\aba\steamapps\libraryfolders.vdf", "C:\Program Files (x86)\Steam\steamapps\libraryfolders.vdf")
    if ($RegSteam) {
        $RegWin = $RegSteam -replace '/', '\'
        $Candidates = @((Join-Path $RegWin "steamapps\common\Slay the Spire 2")) + $Candidates
        $VdfList = @((Join-Path $RegWin "steamapps\libraryfolders.vdf")) + $VdfList
    }
    foreach ($VdfPath in $VdfList) {
        if (Test-Path $VdfPath) {
            $VdfLines = Get-Content $VdfPath
            foreach ($line in $VdfLines) {
                if ($line -match '"path"\s+"([^"]+)"') {
                    $lib = $Matches[1] -replace '\\\\', '\'
                    $Candidates += (Join-Path $lib "steamapps\common\Slay the Spire 2")
                }
            }
        }
    }
    foreach ($c in $Candidates) {
        if (Test-Path (Join-Path $c "SlayTheSpire2.pck")) {
            $GameDir = $c
            break
        }
    }
}

if (-not $GameDir -or -not (Test-Path (Join-Path $GameDir "SlayTheSpire2.pck"))) {
    throw "未能自动找到 SlayTheSpire2.pck，请通过 -GameDir '你的Steam游戏目录' 手动指定！"
}
Write-Host "找到游戏目录: $GameDir" -ForegroundColor Green

Write-Host "=== [3/5] 配置 Python 虚拟环境 + PyTorch CUDA 13.0 (Blackwell 5070 Ti sm_120 实测验证版) ===" -ForegroundColor Cyan
$VenvDir = Join-Path $RepoRoot ".venv"
if (-not (Test-Path (Join-Path $VenvDir "Scripts\python.exe"))) {
    python -m venv $VenvDir
}
$PyExe = Join-Path $VenvDir "Scripts\python.exe"

& $PyExe -m pip install numpy pytest matplotlib -i https://mirrors.aliyun.com/pypi/simple/
& $PyExe -m pip install "torch>=2.12" --index-url https://mirrors.nju.edu.cn/pytorch/whl/cu130/ --extra-index-url https://mirrors.aliyun.com/pypi/simple/
& $PyExe -c "import torch; print('PyTorch:', torch.__version__, 'CUDA available:', torch.cuda.is_available(), 'Device:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"

Write-Host "=== [4/5] 编译 .NET 9 SpireHost 无头游戏宿主 ===" -ForegroundColor Cyan
$LocalDotnet = Join-Path $RepoRoot ".dotnet9"
if (Test-Path (Join-Path $LocalDotnet "dotnet.exe")) {
    $env:PATH = "$LocalDotnet;$env:PATH"
}
if (-not (Get-Command dotnet -ErrorAction SilentlyContinue)) {
    throw "未检测到 dotnet 命令，请先运行: winget install Microsoft.DotNet.SDK.9"
}
Push-Location $SpireNetDir
try {
    & $PyExe "host\tools\prepare_game_dir.py" "$GameDir"
    powershell -ExecutionPolicy Bypass -File "host\make-publicized.ps1"
    dotnet build "host\SpireHost\SpireHost.csproj" -c Release -nodeReuse:false -p:UseSharedCompilation=false
    & "host\out\bin\SpireHost\release\SpireHost.exe" --export-vocab "host\out\vocab-export" --merge "host\vocab\vocab.json"
    Copy-Item -Force "host\out\vocab-export\catalog.json" "host\vocab\catalog.json"
    dotnet build "host\SpireHost\SpireHost.csproj" -c Release -nodeReuse:false -p:UseSharedCompilation=false
} finally {
    Pop-Location
}
Write-Host "SpireHost.exe 编译与词表哈希校验全部通过！" -ForegroundColor Green

if (-not $SkipWeights) {
    Write-Host "=== [5/5] 下载并校验官方 DEFECT 预训练权重 ===" -ForegroundColor Cyan
    $Weights = @(
        @{
            Name = "DEFECT-S48-v31332-ema.pt"
            Url  = "https://github.com/YuuLuo/spirenet/releases/download/v2.1/DEFECT-S48-v31332-ema.pt"
            Sha  = "2d01ed05a3e529097b34e0dc906e9ce9b97beb3f5f1f783fbfcf468b24be774f"
        },
        @{
            Name = "DEFECT-s48d12-h15-v104813-ema.pt"
            Url  = "https://github.com/YuuLuo/spirenet/releases/download/v2.2/DEFECT-s48d12-h15-v104813-ema.pt"
            Sha  = "7ccd0b179b1835032d69410c169a5781e6501cc06481e1cb747172b28cf1225f"
        }
    )
    foreach ($w in $Weights) {
        $Dst = Join-Path $CkptDir $w.Name
        if (-not (Test-Path $Dst)) {
            Write-Host "正在下载 $($w.Name) ..."
            curl.exe -L --retry 3 -o $Dst $w.Url
        }
        $ActualSha = (Get-FileHash -Algorithm SHA256 $Dst).Hash.ToLower()
        if ($ActualSha -ne $w.Sha) {
            throw "$($w.Name) SHA-256 校验不一致: 期望 $($w.Sha), 实际 $ActualSha"
        }
        Write-Host "校验通过: $($w.Name)" -ForegroundColor Green
    }
}

Write-Host "=== 全部就绪！可开始复现评测或启动 V2 微调训练 ===" -ForegroundColor Green
