@echo off
setlocal
cd /d "%~dp0\.."
if not exist "target\release\editor.exe" (
  echo Building release editor...
  cargo build --release -p editor || exit /b 1
)
for %%F in (onnxruntime.dll onnxruntime_providers_shared.dll DirectML.dll) do (
  if not exist "target\release\%%F" if exist "target\debug\%%F" copy /y "target\debug\%%F" "target\release\%%F" >nul
)
if not exist "examples\photobooth\models\matting.onnx" echo [warn] missing examples\photobooth\models\matting.onnx
if not exist "examples\photobooth\assets\cover.png" echo [warn] missing examples\photobooth\assets\cover.png
start "" "target\release\editor.exe" --graph examples\photobooth\photobooth.dgraph --perform %*
