@echo off
setlocal
cd /d "%~dp0"
if not defined CUDA_PATH (
  echo Set CUDA_PATH to a CUDA toolkit with lib\x64\cuda.lib.
  exit /b 1
)
if not defined VCToolsInstallDir (
  for /f "usebackq delims=" %%i in (`"%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do call "%%i\VC\Auxiliary\Build\vcvars64.bat" >nul
)
if not defined VCToolsInstallDir exit /b 1
set "LIB=%CUDA_PATH%\lib\x64;%LIB%"
if not exist ..\build mkdir ..\build
blood check && blood test && blood lint && blood build --release -o ../build/runtime.exe
exit /b %errorlevel%
