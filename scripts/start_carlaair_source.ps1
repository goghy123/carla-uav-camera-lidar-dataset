param(
    [ValidatePattern('^(Town0[1-7]|Town10HD|TestMap)$')]
    [string]$Map = 'Town10HD'
)

$ErrorActionPreference = 'Stop'
$root = (Get-Item -LiteralPath $PSScriptRoot).Parent.Parent.FullName
$editor = Join-Path $root 'UE426\Engine\Binaries\Win64\UE4Editor.exe'
$source = Join-Path $root 'CarlaAir'
$project = Join-Path $source 'Unreal\CarlaUE4'
$level = if ($Map -eq 'TestMap') { 'Goghy/Maps/TestMap/TestMap' } else { "Carla/Maps/$Map" }
if (Get-Process -Name UE4Editor*,CarlaUE4*,AutomationTool* -ErrorAction SilentlyContinue) {
    throw 'Close the other editor or simulator before opening shared maps.'
}
if (Get-NetTCPConnection -State Listen | Where-Object LocalPort -in 2000,2001,2002,41451) {
    throw 'CARLA or AirSim port already in use.'
}
foreach ($rel in 'Carla\Maps','Carla\Static','Goghy') {
    $link = Get-Item -LiteralPath "$project\Content\$rel"
    if ($link.LinkType -ne 'Junction' -or $link.Target -ne "$root\Carla916\Unreal\CarlaUE4\Content\$rel") {
        throw "Unexpected shared asset path: $rel"
    }
}
foreach ($file in $editor,"$project\CarlaUE4.uproject","$project\Content\$level.umap",
                  "$project\Plugins\AirSim\Binaries\Win64\UE4Editor-AirSim.dll") {
    if (!(Test-Path -LiteralPath $file -PathType Leaf)) { throw "Missing $file" }
}
$settings = Join-Path $source 'AirSimConfig\settings.json'
if ($Map -eq 'TestMap') {
    # The road at the world origin is above the default player start.
    $config = Get-Content -LiteralPath $settings -Raw | ConvertFrom-Json
    $config.Vehicles.SimpleFlight | Add-Member -NotePropertyMembers @{ X=0; Y=0; Z=-11 } -Force
    $settings = "$project\Saved\TestMap-$([guid]::NewGuid()).json"
    [IO.File]::WriteAllText($settings, ($config | ConvertTo-Json -Depth 20))
}
$log = "$project\Saved\Logs\source-$Map-$(Get-Date -Format yyyyMMdd-HHmmss).log"
# SimWorldGameMode parses the entire remainder of the command line as the settings path.
$arguments = @("`"$project\CarlaUE4.uproject`"", "/Game/$level", '-game', '-windowed',
               '-ResX=960', '-ResY=540', '-quality-level=Epic', '-carla-rpc-port=2000',
               '-unattended', '-nosplash', '-nosound', '-NoSourceControl', '-NoHotReloadFromIDE',
               '-NoAutoSave', '-NoLiveCoding', '-SkipCompile', '-DisableFrameTraceCapture',
               "-abslog=`"$log`"", '--settings', "`"$settings`"")
$process = Start-Process -FilePath $editor -WorkingDirectory $project -ArgumentList $arguments -PassThru
Write-Output "PID $($process.Id)  $log"
