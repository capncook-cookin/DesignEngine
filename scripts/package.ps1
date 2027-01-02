param(
    [switch]$SkipBuild
)
$ErrorActionPreference = "Stop"
$root = Resolve-Path (Join-Path $PSScriptRoot "..")
Set-Location $root

if (-not $SkipBuild) {
    & cargo build --release -p editor
    if ($LASTEXITCODE -ne 0) { throw "cargo build failed" }
}

$dist = Join-Path $root "dist\DesignEngine"
if (Test-Path $dist) { Remove-Item -Recurse -Force $dist }
New-Item -ItemType Directory -Force $dist | Out-Null

$release = Join-Path $root "target\release"
$files = @("editor.exe", "onnxruntime.dll", "onnxruntime_providers_shared.dll", "DirectML.dll")
foreach ($f in $files) {
    $src = Join-Path $release $f
    if (-not (Test-Path $src)) {
        if ($f -ne "editor.exe") {
            $dbg = Join-Path $root "target\debug\$f"
            if (Test-Path $dbg) { $src = $dbg }
        }
    }
    if (-not (Test-Path $src)) { throw "missing required file: $f (build release + place DLLs in target\release)" }
    Copy-Item $src (Join-Path $dist $f)
}

foreach ($doc in @("README.md", "LICENSE")) {
    Copy-Item (Join-Path $root $doc) (Join-Path $dist $doc)
}

# Shaders ship next to the executable for hot reload on clean machines.
Copy-Item -Recurse (Join-Path $root "engine\shaders") (Join-Path $dist "shaders")

# Example folders: graph + README + local (git-ignored) assets/models when present.
foreach ($example in @(
    @{ name = "photobooth"; graph = "photobooth.dgraph" },
    @{ name = "hand_demo"; graph = "hand_demo.dgraph" }
)) {
    $exampleSrc = Join-Path $root ("examples\" + $example.name)
    if (-not (Test-Path $exampleSrc)) { continue }
    $exampleDst = Join-Path $dist ("examples\" + $example.name)
    New-Item -ItemType Directory -Force $exampleDst | Out-Null
    foreach ($item in @($example.graph, "README.md")) {
        Copy-Item (Join-Path $exampleSrc $item) (Join-Path $exampleDst $item)
    }
    foreach ($dir in @("assets", "models")) {
        $s = Join-Path $exampleSrc $dir
        if (Test-Path $s) {
            Copy-Item -Recurse $s (Join-Path $exampleDst $dir)
        } else {
            Write-Host "[warn] examples\$($example.name)\$dir missing locally; dist copy lacks it"
        }
    }
}

# Dist launchers (dist root is the working directory).
@"
@echo off
setlocal
cd /d "%~dp0"
for %%F in (onnxruntime.dll onnxruntime_providers_shared.dll DirectML.dll) do (
  if not exist "%%F" echo [error] missing %%F & exit /b 1
)
start "" "editor.exe" --graph examples\photobooth\photobooth.dgraph --perform %*
"@ | Set-Content -Encoding ASCII (Join-Path $dist "run_photobooth.bat")

@"
@echo off
setlocal
cd /d "%~dp0"
start "" "editor.exe" --graph examples\photobooth\photobooth.dgraph %*
"@ | Set-Content -Encoding ASCII (Join-Path $dist "edit_photobooth.bat")

@"
@echo off
setlocal
cd /d "%~dp0"
start "" "editor.exe" --graph examples\hand_demo\hand_demo.dgraph %*
"@ | Set-Content -Encoding ASCII (Join-Path $dist "run_hand_demo.bat")

$size = (Get-ChildItem -Recurse -File $dist | Measure-Object Length -Sum).Sum
Write-Host ("packaged {0} ({1:N1} MiB)" -f $dist, ($size / 1MB))
