[CmdletBinding()]
param([switch]$Client, [switch]$Live, [switch]$Mic, [switch]$Screen, [switch]$Speak,
      [switch]$Tools, [int]$Camera = -1, [string]$Media, [string]$Voice,
      [int]$Edge = 640, [string]$MicDevice, [int]$MicThreshold = -43,
      [string]$Profile = "$PSScriptRoot\models\Qwen4-35B-A3B\duplex\profile.json")
$ErrorActionPreference = 'Stop'
$python = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
if ($Live) {
    $Speak = $true
    if (!$Media) { $Mic = $true }
    if (!$Media -and $Camera -lt 0) { $Screen = $true }
}
if ($Media -and (Test-Path -LiteralPath $Media -PathType Leaf -ErrorAction SilentlyContinue)) {
    $Media = (Resolve-Path -LiteralPath $Media).Path
}
Push-Location (Join-Path $PSScriptRoot 'terminal')
try {
    if ($Client -or $Mic -or $Screen -or $Speak -or $Media -or $Camera -ge 0 -or $Tools) {
        $flags = @('--edge', "$Edge", '--mic-threshold', "$MicThreshold")
        if ($Mic) { $flags += '--mic' }
        if ($Screen) { $flags += '--screen' }
        if ($Camera -ge 0) { $flags += @('--camera', "$Camera") }
        if ($Media) { $flags += @('--media', $Media) }
        if ($Speak) { $flags += '--speak' }
        if ($Voice) { $flags += @('--voice', $Voice) }
        if ($MicDevice) { $flags += @('--mic-device', $MicDevice) }
        if ($Tools) { $flags += '--tools' }
        & $python -X utf8 -u -m serve.duplex_client @flags
    } else {
        $env:STRATA_DUPLEX_PORT = '18241'
        & $python -X utf8 -u -m serve.server --engine strata --config $Profile --offline --no-api-key --host 127.0.0.1 --port 18240
    }
    if ($LASTEXITCODE -ne 0) { throw "Strata stopped ($LASTEXITCODE)" }
} finally {
    Pop-Location
}
