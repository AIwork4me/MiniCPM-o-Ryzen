@echo off
setlocal
pushd "%~dp0" || exit /b 1
if not exist "CPMoRyzen.exe" call build.cmd
if not exist "CPMoRyzen.exe" (
  pause
  popd
  exit /b 1
)
start "" "%CD%\CPMoRyzen.exe"
popd
