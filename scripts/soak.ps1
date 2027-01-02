param(
    [int]$Seconds = 1800,
    [string]$Exe = "",
    [string]$Graph = "",
    [string]$OutLog = ""
)
$ErrorActionPreference = "Stop"
$root = Resolve-Path (Join-Path $PSScriptRoot "..")
Set-Location $root

if (-not $Exe) {
    $distExe = Join-Path $root "dist\DesignEngine\editor.exe"
    if (Test-Path $distExe) { $Exe = $distExe } else { $Exe = Join-Path $root "target\release\editor.exe" }
}
if (-not (Test-Path $Exe)) { throw "editor executable not found: $Exe" }
if (-not $Graph) {
    $Graph = Join-Path $root "examples\photobooth\photobooth.dgraph"
    if (-not (Test-Path $Graph)) {
        $alt = Join-Path $root "examples\photobooth\photobooth.dgraph"
        if (Test-Path $alt) { $Graph = $alt }
    }
}
if (-not $OutLog) { $OutLog = Join-Path $root "dist\soak.log" }
$logPath = $OutLog
New-Item -ItemType Directory -Force (Split-Path $logPath) | Out-Null

$errLog = "$logPath.editor.err"
$stdoutLog = "$logPath.editor.out"
Remove-Item $errLog, $stdoutLog -ErrorAction SilentlyContinue
"soak start $(Get-Date -Format o) seconds=$Seconds exe=$Exe graph=$Graph" | Set-Content -Encoding UTF8 $logPath
$argLine = "--graph `"$Graph`" --bench $Seconds"
$proc = Start-Process -FilePath $Exe -ArgumentList $argLine -PassThru -RedirectStandardError $errLog -RedirectStandardOutput $stdoutLog
Write-Host "soak pid $($proc.Id), logging to $logPath"

$start = Get-Date
while (-not $proc.HasExited) {
    $mem = "n/a"
    try {
        $v = & nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits 2>$null
        if ($LASTEXITCODE -eq 0 -and $v) { $mem = ($v | Select-Object -First 1).Trim() }
    } catch { }
    $fps = ""
    if (Test-Path $errLog) {
        $lines = Get-Content $errLog -ErrorAction SilentlyContinue
        $last = $lines | Where-Object { $_ -like "editor fps:*" } | Select-Object -Last 1
        if ($last) { $fps = $last.Trim() }
    }
    $elapsed = [int]((Get-Date) - $start).TotalSeconds
    "{0} t={1}s vram_mb,gpu%= {2} {3}" -f (Get-Date -Format o), $elapsed, $mem, $fps | Add-Content -Encoding UTF8 $logPath
    Start-Sleep -Seconds 10
}

$elapsed = [int]((Get-Date) - $start).TotalSeconds
$cookErrors = @(Get-Content $errLog -ErrorAction SilentlyContinue | Where-Object { $_ -like "*cook error*" -and $_ -notlike "*not ready*" })
$fpsLines = @(Get-Content $errLog -ErrorAction SilentlyContinue | Where-Object { $_ -like "editor fps:*" })
"soak end elapsed=${elapsed}s fps_samples=$($fpsLines.Count) cook_errors=$($cookErrors.Count)" | Add-Content -Encoding UTF8 $logPath
$cookErrors | Select-Object -First 20 | ForEach-Object { "cook error: $_" | Add-Content -Encoding UTF8 $logPath }
Write-Host "soak finished: $elapsed s, cook errors: $($cookErrors.Count), log: $logPath"
