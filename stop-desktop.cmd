@echo off
setlocal
pushd "%~dp0" || exit /b 1
python desktop_first.py --stop
set "status=%errorlevel%"
popd
if "%status%"=="0" (timeout /t 5 /nobreak >nul) else pause
exit /b %status%
