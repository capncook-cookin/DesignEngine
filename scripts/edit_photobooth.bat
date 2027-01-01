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
start "" "target\release\editor.exe" --graph examples\photobooth\photobooth.dgraph %*
