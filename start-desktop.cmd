@echo off
setlocal
pushd "%~dp0" || exit /b 1
python desktop_first.py %*
set "status=%errorlevel%"
popd
if not "%status%"=="0" pause
exit /b %status%
