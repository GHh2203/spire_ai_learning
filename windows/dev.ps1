[CmdletBinding()]
param(
    [ValidateSet('Build','Preview','Capture','UiTest','Test','Stage','Playtest','Probe','Serve','SyncCheck','InitCpu','Chat','H100Test','H100Serve')]
    [string]$Task = 'Test',
    [ValidateSet('solo','coop')][string]$Profile = 'solo',
    [string]$Checkpoint = '',
    [string]$Python = 'python',
    [string]$Lab = '',
    [string]$Refs = '',
    [string]$Godot = '',
    [string]$GameDir = '',
    [switch]$SmokeOnly
)

$ErrorActionPreference = 'Stop'
$repo = Split-Path -Parent $PSScriptRoot
if (!$Lab) { $Lab = Split-Path -Parent $repo }
$Lab = (Resolve-Path -LiteralPath $Lab).Path
if (!$Refs) { $Refs = Join-Path $Lab 'refs' }
if (!$Godot) { $Godot = Join-Path $Lab 'engine\Godot_v4.5.1-stable_mono_win64\Godot_v4.5.1-stable_mono_win64.exe' }
if ($Checkpoint) { $Checkpoint = (Resolve-Path -LiteralPath $Checkpoint).Path }
$advisor = Join-Path $repo 'learning\github_projects\spire-advisor'
$mod = Join-Path $advisor 'mod'
$server = Join-Path $advisor 'server'
$preview = Join-Path $PSScriptRoot 'preview'
$dll = Join-Path $mod 'bin\Release\net9.0\SpireAdvisor.dll'
$cpu = Join-Path $Lab 'py-cpu\Scripts\python.exe'
$baseline = Join-Path $Lab 'models\baseline\DEFECT-S48-v31332-ema.pt'
$dotnet = Join-Path $Lab 'dotnet\dotnet.exe'

function Assert-Success([string]$Step) {
    if ($LASTEXITCODE -ne 0) { throw "$Step failed (exit $LASTEXITCODE)" }
}
function Assert-File([string]$File) {
    if (!(Test-Path -LiteralPath $File -PathType Leaf)) { throw "Missing file $File" }
}
function Build-Advisor {
    foreach ($ref in 'sts2.publicized.dll','GodotSharp.dll','0Harmony.dll') {
        Assert-File (Join-Path $Refs $ref)
    }
    & $dotnet build "$mod\SpireAdvisor.csproj" -c Release "-p:Sts2RefsDir=$Refs" -p:NuGetAudit=false -v:q
    Assert-Success 'Mod build'
    Assert-File $dll
}
function Build-Preview {
    Assert-File $Godot
    $packages = Join-Path (Split-Path -Parent $Godot) 'GodotSharp\Tools\nupkgs'
    if (!(Test-Path -LiteralPath $packages)) { throw 'Use the .NET build of Godot 4.5.1' }
    $config = Join-Path $preview 'NuGet.Config'
    $escaped = [System.Security.SecurityElement]::Escape($packages)
    $xml = '<configuration><packageSources><clear/><add key="Offline" value="' + $escaped + '"/></packageSources></configuration>'
    if (!(Test-Path -LiteralPath $config) -or [IO.File]::ReadAllText($config).StartsWith('<configuration><packageSources><clear/><add key="Offline"')) {
        [IO.File]::WriteAllText($config, $xml)
    }
    Push-Location -LiteralPath $preview
    try {
        & $dotnet build SpireMatePreview.csproj -v:q
        Assert-Success 'Preview build'
    } finally { Pop-Location }
}
function Invoke-SceneCheck([switch]$Capture) {
    $console = $Godot -replace '\.exe$', '_console.exe'
    Assert-File $console
    if ($Capture) {
        $label = 'capture'
        $arguments = @('--path','.','--resolution','1440x900','--','--capture')
        $markers = @('CAPTURES_OK')
    } else {
        $env:SPIREMATE_TEST_DLL = $dll
        $label = 'ui'
        $arguments = @('--headless','--path','.','--','--test')
        $markers = @('UI_CHECKS_OK','RELEASE_DOCK_OK')
    }
    $out = Join-Path $Lab "$label.out.log"
    Push-Location -LiteralPath $preview
    try {
        & $console --quit-after 1200 @arguments | Tee-Object -FilePath $out
        Assert-Success 'Godot'
    } finally { Pop-Location }
    $log = Get-Content -Raw -LiteralPath $out
    foreach ($marker in $markers) {
        if (!$log.Contains($marker)) { throw "Godot did not report $marker" }
    }
}
function Invoke-ModelProbe {
    if (!$Checkpoint) { $file = $baseline } else { $file = $Checkpoint }
    Assert-File $cpu
    Assert-File $file
    & $cpu -B "$PSScriptRoot\probe.py" $file
    Assert-Success 'TCP model probe'
}
function Test-AdvisorServer {
    Assert-File $cpu
    & $cpu -B -m pip check
    Assert-Success 'Python dependency check'
    Push-Location -LiteralPath $server
    try {
        & $cpu -B -m pytest tests -q -rs -p no:cacheprovider --disable-warnings --tb=short | Tee-Object -FilePath "$Lab\cpu-tests.log"
        Assert-Success 'Server tests'
    } finally { Pop-Location }
    if ($Checkpoint -or (Test-Path -LiteralPath $baseline)) { Invoke-ModelProbe }
    else { Write-Output 'No local reference checkpoint. Skipped optional TCP probe.' }
}
function Initialize-Cpu {
    if (Test-Path -LiteralPath $cpu) { throw "Environment already exists at $cpu" }
    & $Python -c "import sys; assert sys.version_info[:2] == (3, 12) and sys.maxsize > 2**32, 'Use Python 3.12 x64'"
    Assert-Success 'Python version check'
    & $Python -m venv "$Lab\py-cpu"
    Assert-Success 'Create venv'
    & $cpu -m pip install -r "$PSScriptRoot\requirements-cpu.txt"
    Assert-Success 'Python packages'
    & $cpu -m pip install --index-url https://download.pytorch.org/whl/cpu --no-deps 'torch==2.14.1+cpu'
    Assert-Success 'CPU PyTorch'
    & $cpu -m pip check
    Assert-Success 'Python dependency check'
}
function Test-H100 {
    Assert-File $cpu
    & $cpu -B "$PSScriptRoot\probe_h100.py" "$Lab\models"
    Assert-Success 'H100 real weights and automatic routing'
}
function Start-AdvisorServer {
    Assert-File $cpu
    if ($Task -eq 'H100Serve') {
        $env:SPIREMATE_DATA_DIR = Join-Path $Lab 'data\h100'
        & $cpu -B "$PSScriptRoot\h100.py" auto --models "$Lab\models"
        Assert-Success 'Combined H100 service'
        return
    }
    $models = Join-Path $Lab "models\$Profile"
    [IO.Directory]::CreateDirectory($models) | Out-Null
    if (!(Get-ChildItem -LiteralPath $models -Filter '*.pt' -File)) {
        throw "No exported .pt files in $models. No server started."
    }
    $port = if ($Profile -eq 'solo') { 47811 } else { 47812 }
    $env:SPIREMATE_DATA_DIR = Join-Path $Lab "data\$Profile"
    if ($Profile -eq 'coop' -and (Test-Path "$Lab\models\router\coop_router_best_val.pt")) {
        & $cpu -B "$PSScriptRoot\h100.py" coop --models "$Lab\models"
        Assert-Success 'H100 multiplayer service'
        return
    }
    & $cpu -B "$server\advisor_server.py" --host 127.0.0.1 --port $port --model auto --device cpu --models-dir $models --vocab-dir "$advisor\vocab"
    Assert-Success 'Local advisor server'
}
function Get-SyncStatus {
    $env:GIT_TERMINAL_PROMPT = '0'
    $same = $false
    $origin = & git remote get-url origin
    Assert-Success 'Read origin'
    $gh = Get-Command gh.exe -ErrorAction SilentlyContinue
    if (!$gh) {
        $portable = Join-Path $env:LOCALAPPDATA 'Programs\GitHub CLI\gh.exe'
        if (Test-Path -LiteralPath $portable) { $gh = Get-Command $portable }
    }
    # Git transport and api.github.com can have different connectivity.
    if ($gh -and $origin -eq 'https://github.com/GHh2203/spire_ai_learning.git') {
        $remoteHead = & $gh.Source api repos/GHh2203/spire_ai_learning/branches/learn --jq .commit.sha
        if ($LASTEXITCODE -eq 0 -and $remoteHead -match '^[a-f0-9]{40}$') {
            $localHead = & git rev-parse --verify --quiet refs/remotes/origin/learn
            $same = ($LASTEXITCODE -eq 0 -and $localHead -eq $remoteHead)
        }
    }
    if ($same) { Write-Output "GitHub confirms origin/learn $remoteHead" }
    else {
        & git -c http.lowSpeedLimit=64 -c http.lowSpeedTime=15 -c http.version=HTTP/1.1 fetch --no-tags --no-recurse-submodules origin 'refs/heads/learn:refs/remotes/origin/learn'
        Assert-Success 'Fetch origin/learn'
    }
    & git status --short --branch
    Assert-Success 'Git status'
    Write-Output 'Counts: upstream-only, local-only'
    & git rev-list --left-right --count origin/learn...HEAD
    Assert-Success 'Compare branches'
}

# Keep interactive training terminals unchanged when invoked from PowerShell.
$vars = @('DOTNET_ROOT','DOTNET_ROOT_X64','DOTNET_CLI_TELEMETRY_OPTOUT','DOTNET_NOLOGO','PATH',
    'CUDA_VISIBLE_DEVICES','OMP_NUM_THREADS','MKL_NUM_THREADS','PYTHONUTF8','PYTHONDONTWRITEBYTECODE',
    'PYTEST_DISABLE_PLUGIN_AUTOLOAD','SPIREMATE_DATA_DIR','SPIREMATE_TEST_DLL','SPIREMATE_QA','GIT_TERMINAL_PROMPT')
$before = @{}
foreach ($key in $vars) { $before[$key] = [Environment]::GetEnvironmentVariable($key) }
Push-Location -LiteralPath $repo
try {
    if ($Task -eq 'SyncCheck') { Get-SyncStatus; return }
    $env:CUDA_VISIBLE_DEVICES = '-1'
    $env:OMP_NUM_THREADS = '2'
    $env:MKL_NUM_THREADS = '2'
    $env:PYTHONUTF8 = '1'
    $env:PYTHONDONTWRITEBYTECODE = '1'
    $env:PYTEST_DISABLE_PLUGIN_AUTOLOAD = '1'
    $env:SPIREMATE_DATA_DIR = Join-Path $Lab 'data\test'
    if ($Task -eq 'InitCpu') { Initialize-Cpu; return }
    if ($Task -eq 'Chat') {
        & $cpu -B "$server\companion_server.py" --data-dir "$Lab\data\companion"
        Assert-Success 'Companion service'
        return
    }
    if ($Task -eq 'H100Test') { Test-H100; return }
    if ($Task -in 'Serve','H100Serve') { Start-AdvisorServer; return }
    if ($Task -eq 'Probe') { Invoke-ModelProbe; return }
    if (!(Test-Path -LiteralPath $dotnet)) { $dotnet = (Get-Command dotnet.exe).Source }
    $env:DOTNET_ROOT = Split-Path -Parent $dotnet
    $env:DOTNET_ROOT_X64 = $env:DOTNET_ROOT
    $env:PATH = $env:DOTNET_ROOT + ';' + $env:PATH
    $env:DOTNET_CLI_TELEMETRY_OPTOUT = '1'
    $env:DOTNET_NOLOGO = '1'
    if ($Task -notin 'Preview','Capture') { Build-Advisor }
    if ($Task -eq 'Build') { Write-Output $dll; return }
    Build-Preview
    if ($Task -eq 'Preview') {
        & $Godot --path $preview
        return
    }
    if ($Task -eq 'Capture') { Invoke-SceneCheck -Capture; return }
    Invoke-SceneCheck
    if ($Task -eq 'UiTest') { return }
    Test-AdvisorServer
    if (Test-Path "$Lab\models\router\coop_router_best_val.pt") { Test-H100 }
    if ($Task -in 'Stage','Playtest') {
        $stageDir = Join-Path $Lab 'output\SpireAdvisor'
        [IO.Directory]::CreateDirectory($stageDir) | Out-Null
        Copy-Item -LiteralPath $dll,"$mod\SpireAdvisor.json" -Destination $stageDir
        $staged = Join-Path $stageDir 'SpireAdvisor.dll'
        if ((Get-FileHash $staged).Hash -ne (Get-FileHash $dll).Hash) { throw 'DLL copy mismatch' }
        $serverDir = Join-Path $Lab 'output\server'
        [IO.Directory]::CreateDirectory("$serverDir\spiremate") | Out-Null
        [IO.Directory]::CreateDirectory("$serverDir\spire") | Out-Null
        Copy-Item -Path "$server\spire\*.py" -Destination "$serverDir\spire"
        Copy-Item -Path "$server\*.py" -Destination $serverDir
        Copy-Item -Path "$server\spiremate\*.py" -Destination "$serverDir\spiremate"
        & $cpu -B "$serverDir\companion_server.py" --help | Out-Null
        Assert-Success 'Staged chat imports'
        Write-Output "Staged DLL at $stageDir and matching Python overlay at $serverDir"
    }
    if ($Task -eq 'Playtest') {
        Assert-File "$Lab\dotnet\dotnet.exe"
        if (!$GameDir) {
            $steam = (Get-ItemProperty -LiteralPath 'HKCU:\Software\Valve\Steam' -Name SteamPath -ErrorAction SilentlyContinue).SteamPath
            if (!$steam) { throw 'Specify -GameDir with the game installation path' }
            $GameDir = Join-Path $steam 'steamapps\common\Slay the Spire 2'
        }
        Assert-File "$GameDir\release_info.json"
        $qa = Join-Path $Lab ('qa-' + (Get-Date -Format 'yyyyMMdd-HHmmss-fff'))
        $env:SPIREMATE_QA = $qa
        Write-Output "Isolated test directory $qa"
        & $cpu -B "$PSScriptRoot\build_playtest.py" $Lab $GameDir $Refs
        Assert-Success 'Seat host and catalog'
        & $dotnet build "$PSScriptRoot\bridge\Bridge.csproj" "-p:AdvisorPath=$staged" "-p:ArtifactsPath=$qa\bridge" -p:NuGetAudit=false -c Release -v:q
        Assert-Success 'Release bridge build'
        & $cpu -B "$PSScriptRoot\test_release_loop.py" $Lab ($Godot -replace '\.exe$', '_console.exe')
        Assert-Success 'Release UI and chat'
        & $cpu -B "$PSScriptRoot\test_client_bridge.py" $Lab
        Assert-Success 'Release client and four-seat combat'
        if (!$SmokeOnly) {
            & $cpu -u -B "$PSScriptRoot\playtest.py" $Lab
            Assert-Success 'Full H100 episodes'
        }
    }
} finally {
    Pop-Location
    foreach ($key in $vars) { Set-Item -LiteralPath "Env:$key" -Value $before[$key] }
}
