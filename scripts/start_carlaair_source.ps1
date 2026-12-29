param(
    [ValidatePattern('^[\p{L}\p{Nd}_]+$')]
    [string]$Map = 'Town10HD',
    [ValidatePattern('^Goghy/Maps/([\p{L}\p{Nd}_]+/)*[\p{L}\p{Nd}_]+$')]
    [string]$CustomLevel,
    [switch]$Managed,
    [string]$StopFile,
    [string]$ReleaseRoot,
    [string]$SourceRoot,
    [string]$EngineRoot,
    [switch]$Status
)

$ErrorActionPreference = 'Stop'
function Get-CarlaPorts {
    [Net.NetworkInformation.IPGlobalProperties]::GetIPGlobalProperties().GetActiveTcpListeners().Port |
        Where-Object { $_ -in 2000,2001,2002,41451,8000 } | Sort-Object -Unique
}

if ($Status) {
    [Console]::OutputEncoding = [Text.UTF8Encoding]::new($false)
    $processes = Get-CimInstance Win32_Process -Filter "Name LIKE 'UE4Editor%' OR Name LIKE 'CarlaUE4%' OR Name LIKE 'python%' OR Name = 'powershell.exe'"
    $manager = @($processes | Where-Object { $_.Name -eq 'powershell.exe' -and $_.CommandLine -match 'start_carlaair_source\.ps1.*-Managed' })
    $collectors = @($processes | Where-Object {
        $_.Name -like 'python*' -and $_.CommandLine -match 'collect_(uavdataset|all_routes)\.py' -and
            $_.CommandLine -notmatch '--plan-only'
    })
    $simulators = foreach ($p in $processes) {
        if ($p.Name -notmatch '^(UE4Editor|CarlaUE4)') { continue }
        $mapName = if ($p.CommandLine -match '/Game/(?:[^\s/]+/)*([\w]+)') { $Matches[1] } else { '' }
        [ordered]@{ pid=$p.ProcessId; map=$mapName; managed=$p.CommandLine -match '-CarlaDashboard';
                    supervised=$p.ParentProcessId -in $manager.ProcessId }
    }
    @{ simulators=@($simulators); ports=@(Get-CarlaPorts); collectors=@($collectors.ProcessId | Where-Object { $_ }) } |
        ConvertTo-Json -Depth 4 -Compress
    exit
}

function Close-CarlaWindow([System.Diagnostics.Process]$Instance) {
    # During startup MainWindowHandle can be unset. Only target our own UE game window.
    Add-Type -Name GameWindow -Namespace CarlaAir -MemberDefinition @'
[System.Runtime.InteropServices.DllImport("user32.dll", CharSet=System.Runtime.InteropServices.CharSet.Unicode)]
public static extern System.IntPtr FindWindowEx(System.IntPtr parent, System.IntPtr after, string cls, System.IntPtr title);
[System.Runtime.InteropServices.DllImport("user32.dll")]
public static extern uint GetWindowThreadProcessId(System.IntPtr window, out uint owner);
[System.Runtime.InteropServices.DllImport("user32.dll")]
public static extern bool PostMessage(System.IntPtr window, uint message, System.IntPtr w, System.IntPtr l);
'@
    $handle = [IntPtr]::Zero
    while (!$Instance.HasExited) {
        $handle = [CarlaAir.GameWindow]::FindWindowEx(0, $handle, 'UnrealWindow', 0)
        if ($handle -eq [IntPtr]::Zero) { break }
        [uint32]$owner = 0
        [void][CarlaAir.GameWindow]::GetWindowThreadProcessId($handle, [ref]$owner)
        if ($owner -eq $Instance.Id) {
            return [CarlaAir.GameWindow]::PostMessage($handle, 0x10, 0, 0)
        }
    }
    return $Instance.HasExited
}

$root = (Get-Item -LiteralPath $PSScriptRoot).Parent.Parent.FullName
$defaultSource = Join-Path $root 'CarlaAir'
if ($ReleaseRoot) {
    $source = $ReleaseRoot
    $working = Join-Path $source 'WindowsNoEditor'
    $project = Join-Path $working 'CarlaUE4'
    $binary = Join-Path $project 'Binaries\Win64\CarlaUE4-Win64-Shipping.exe'
} else {
    $source = if ($SourceRoot) { $SourceRoot } else { $defaultSource }
    if (!$EngineRoot) { $EngineRoot = Join-Path $root 'UE426' }
    $binary = Join-Path $EngineRoot 'Engine\Binaries\Win64\UE4Editor.exe'
    $project = Join-Path $source 'Unreal\CarlaUE4'
    $working = $project
}
$level = if ($CustomLevel) {
    if (($CustomLevel -split '/')[-1] -cne $Map -or $Map -match '^(Town0[1-7]|Town10HD)$') {
        throw 'Custom level does not match the selected map.'
    }
    $CustomLevel
} elseif ($Map -eq 'TestMap') {
    'Goghy/Maps/TestMap/TestMap'
} elseif ($Map -match '^(Town0[1-7]|Town10HD)$') {
    "Carla/Maps/$Map"
} else {
    throw 'Specify a matching -CustomLevel under Goghy/Maps.'
}
if (Get-Process -Name UE4Editor*,CarlaUE4*,AutomationTool* -ErrorAction SilentlyContinue) {
    throw 'Close the other editor or simulator before opening shared maps.'
}
if (Get-CarlaPorts) {
    throw 'CARLA or AirSim port already in use.'
}
if (!$ReleaseRoot -and $source -eq $defaultSource) {
    foreach ($rel in 'Carla\Maps','Carla\Static','Goghy') {
        $link = Get-Item -LiteralPath "$project\Content\$rel"
        if ($link.LinkType -ne 'Junction' -or $link.Target -ne "$root\Carla916\Unreal\CarlaUE4\Content\$rel") {
            throw "Unexpected shared asset path: $rel"
        }
    }
}
$settings = Join-Path $source 'AirSimConfig\settings.json'
$required = @($binary, $settings, "$project\Content\$level.umap")
if (!$ReleaseRoot) {
    $required += @("$project\CarlaUE4.uproject","$project\Plugins\AirSim\Binaries\Win64\UE4Editor-AirSim.dll")
}
foreach ($file in $required) {
    if (!(Test-Path -LiteralPath $file -PathType Leaf)) { throw "Missing $file" }
}
if ($Map -eq 'TestMap') {
    # The road at the world origin is above the default player start.
    $config = Get-Content -LiteralPath $settings -Raw | ConvertFrom-Json
    $config.Vehicles.SimpleFlight | Add-Member -NotePropertyMembers @{ X=0; Y=0; Z=-11 } -Force
    $settings = "$project\Saved\TestMap-$([guid]::NewGuid()).json"
    [IO.File]::WriteAllText($settings, ($config | ConvertTo-Json -Depth 20))
}
$kind = if ($ReleaseRoot) { 'release' } else { 'source' }
$log = "$project\Saved\Logs\$kind-$Map-$(Get-Date -Format yyyyMMdd-HHmmss).log"
# SimWorldGameMode parses the entire remainder of the command line as the settings path.
$arguments = if ($ReleaseRoot) {
    @($Map, '-TexturePoolSize=2048')
} else {
    @("`"$project\CarlaUE4.uproject`"", "/Game/$level", '-game', '-NoSourceControl', '-NoHotReloadFromIDE',
      '-NoAutoSave', '-NoLiveCoding', '-SkipCompile', '-DisableFrameTraceCapture')
}
$arguments += @('-windowed', '-ResX=960', '-ResY=540', '-quality-level=Epic', '-carla-rpc-port=2000',
                '-unattended', '-nosplash', '-nosound', "-abslog=`"$log`"")
if ($Managed) { $arguments += '-CarlaDashboard' }
if ($Managed -and !$ReleaseRoot) {
    # Avoid a UE4.26 render-thread crash rebuilding distance fields during sensor startup.
    $arguments += '-ini:Engine:[/Script/Engine.RendererSettings]:r.GenerateMeshDistanceFields=False'
}
$arguments += @('--settings', "`"$settings`"")
$process = Start-Process -FilePath $binary -WorkingDirectory $working -ArgumentList $arguments -PassThru -WindowStyle Normal
Write-Output "PID $($process.Id)  $log"
if ($Managed) {
    # Only the instance launched here may be closed by this job.
    try {
        $deadline = (Get-Date).AddMinutes(5)
        while ($true) {
            if ($process.HasExited) { throw "Simulator exited during startup. See $log" }
            $process.Refresh()
            if ($StopFile -and (Test-Path -LiteralPath $StopFile) -and $process.MainWindowHandle -ne 0) {
                Write-Output 'STOPPED'
                return
            }
            if ((Get-Date) -gt $deadline) { throw "Timeout waiting for CARLA and AirSim. See $log" }
            $ports = (Get-NetTCPConnection -State Listen -OwningProcess $process.Id -ErrorAction SilentlyContinue).LocalPort
            if ($ports -contains 2000 -and $ports -contains 41451) { break }
            Start-Sleep -Seconds 2
        }
        Write-Output 'READY'
        [void][Console]::ReadLine()
    } finally {
        $process.Refresh()
        if (!$process.HasExited -and !($process.CloseMainWindow() -or (Close-CarlaWindow $process)) -and !$ReleaseRoot) {
            throw "Close the simulation window manually (PID $($process.Id))."
        }
        # Shipping can lose its window but keep both RPC servers alive after load_world.
        # Use only the process object returned by our own Start-Process, never a name lookup.
        if ($ReleaseRoot -and !$process.WaitForExit(15000)) {
            if (!$process.HasExited) { $process.Kill() }
        }
        if (!$process.WaitForExit(60000)) { throw "Simulator did not exit (PID $($process.Id))." }
        $deadline = (Get-Date).AddSeconds(15)
        while (Get-CarlaPorts) {
            if ((Get-Date) -gt $deadline) { throw "Ports still in use: $(Get-CarlaPorts)" }
            Start-Sleep -Milliseconds 500
        }
    }
}
