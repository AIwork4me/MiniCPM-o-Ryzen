@echo off
setlocal
pushd "%~dp0" || exit /b 1
set "CSC=%SystemRoot%\Microsoft.NET\Framework64\v4.0.30319\csc.exe"
if not exist "%CSC%" (
  echo Missing .NET Framework 4.x x64 C# compiler. See README.md.
  popd
  exit /b 1
)
if not exist "host.py" goto :fail
"%CSC%" /nologo /codepage:65001 /target:winexe /platform:x64 /optimize+ /unsafe+ /out:CPMoRyzen.test.exe /reference:System.dll /reference:System.Core.dll /reference:System.Drawing.dll /reference:System.Windows.Forms.dll /reference:System.Net.Http.dll /reference:System.Web.Extensions.dll App.cs Audio.cs Session.cs Camera.cs
if errorlevel 1 goto :fail
start "" /wait "%CD%\CPMoRyzen.test.exe" --self-test
if errorlevel 1 goto :fail
move /y "CPMoRyzen.test.exe" "CPMoRyzen.exe" >nul
if errorlevel 1 goto :fail
echo Built and self-tested CPMoRyzen.exe. No microphone or camera opened.
popd
exit /b 0
:fail
echo Build or self-test failed. Close the app before rebuilding. See README.md.
popd
exit /b 1
