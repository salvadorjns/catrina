@echo off
rem ==========================================================================================
rem  CATRINA @VERSION@ (build @BUILD@) - single-file installer for Windows 10 (1809+) and 11, 64-bit.
rem  Double click this file. No administrator rights are needed; nothing has to be extracted first.
rem  The program is inside this file; it is unpacked into %LOCALAPPDATA%\CATRINA\source and then the
rem  installer of that folder (installer\install_windows.bat) is run: a private Python 3.12 and every
rem  library go into %LOCALAPPDATA%\CATRINA. Options are passed on (--root D:\CATRINA, --no-shortcut).
rem  Running it again updates CATRINA.
rem ==========================================================================================
setlocal EnableExtensions
title CATRINA @VERSION@ installer
set "ROOT=%LOCALAPPDATA%\CATRINA"
if /i "%~1"=="--root" set "ROOT=%~2"
if not exist "%ROOT%" mkdir "%ROOT%"
set "SRCDIR=%ROOT%\source"
echo CATRINA @VERSION@ (build @BUILD@)
echo ==^> Unpacking the program into %SRCDIR%
set "CATRINA_SELF=%~f0"
set "CATRINA_SRC=%SRCDIR%"
powershell -NoProfile -ExecutionPolicy Bypass -Command ^
  "$ErrorActionPreference='Stop';" ^
  "$t=[IO.File]::ReadAllText($env:CATRINA_SELF);" ^
  "$m=[char]10+'__CATRINA_'+'PAYLOAD_BELOW__';" ^
  "$i=$t.LastIndexOf($m); if($i -lt 0){throw 'the installer file is damaged (no payload); download it again'};" ^
  "$b=[Convert]::FromBase64String($t.Substring($i+$m.Length));" ^
  "$z=Join-Path $env:TEMP 'catrina_payload.zip'; [IO.File]::WriteAllBytes($z,$b);" ^
  "$new=$env:CATRINA_SRC+'.new'; if(Test-Path $new){Remove-Item -Recurse -Force $new};" ^
  "Expand-Archive -LiteralPath $z -DestinationPath $new -Force; Remove-Item $z;" ^
  "if(Test-Path $env:CATRINA_SRC){Remove-Item -Recurse -Force $env:CATRINA_SRC};" ^
  "Rename-Item $new (Split-Path $env:CATRINA_SRC -Leaf)"
if errorlevel 1 (
  echo.
  echo ERROR: the program could not be unpacked ^(see the message above^). Download the installer again;
  echo        if it happens again, check that %ROOT% is writable and that the disk is not full.
  echo.
  pause
  exit /b 1
)
for /d %%D in ("%SRCDIR%\CATRINA_*") do set "TREE=%%D"
if not defined TREE (
  echo ERROR: unexpected content in %SRCDIR%
  pause
  exit /b 1
)
call "%TREE%\installer\install_windows.bat" %*
exit /b %ERRORLEVEL%
