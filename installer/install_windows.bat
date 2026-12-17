@echo off
rem ==========================================================================================
rem  CATRINA 1.0 installer for Windows 10 (1809 or newer) and Windows 11, 64-bit.
rem  Double click this file. No administrator rights are needed.
rem  Options:  --root D:\CATRINA   install somewhere else (e.g. if the user folder path is long)
rem            --no-shortcut       do not create shortcuts
rem  Everything goes to %LOCALAPPDATA%\CATRINA ; the log is install.log there.
rem ==========================================================================================
setlocal EnableExtensions
title CATRINA 1.0 installer
cd /d "%~dp0"
if not exist "%~dp0windows_setup.py" goto notextracted
if not exist "%~dp0..\pyproject.toml" goto notextracted

set "ROOT=%LOCALAPPDATA%\CATRINA"
if /i "%~1"=="--root" set "ROOT=%~2"
if not exist "%ROOT%" mkdir "%ROOT%"
set "LOG=%ROOT%\install.log"
set "PY=%ROOT%\python\python.exe"
set "PYURL=https://www.python.org/ftp/python/3.12.10/python-3.12.10-amd64.exe"
set "PORTURL=https://github.com/astral-sh/python-build-standalone/releases/download/20250818/cpython-3.12.11%%2B20250818-x86_64-pc-windows-msvc-install_only.tar.gz"
echo CATRINA 1.0 - Chemical Atoms via Topology: Relativistic Integration and Numerical Analysis
echo Install folder: %ROOT%
echo.
>>"%LOG%" echo ==== install_windows.bat started %DATE% %TIME%

if exist "%PY%" goto havepy
echo ==^> Step 0: getting a private Python 3.12 (about 25 MB)
set "PYEXE=%TEMP%\catrina-python-3.12.10-amd64.exe"
call :download "%PYURL%" "%PYEXE%"
if not exist "%PYEXE%" goto portable
echo     installing Python for this user ...
"%PYEXE%" /quiet InstallAllUsers=0 TargetDir="%ROOT%\python" Include_launcher=0 Include_test=0 Include_doc=0 Include_tcltk=0 PrependPath=0 Shortcuts=0 AssociateFiles=0 Include_pip=1
>>"%LOG%" echo python installer exit code %ERRORLEVEL%
if exist "%PY%" goto havepy
:portable
echo     the official installer did not work here; using the portable Python build
set "PYTGZ=%TEMP%\catrina-python-portable.tar.gz"
call :download "%PORTURL%" "%PYTGZ%"
if not exist "%PYTGZ%" goto nopython
if exist "%ROOT%\python" rmdir /s /q "%ROOT%\python"
tar -xzf "%PYTGZ%" -C "%ROOT%"
if not exist "%PY%" goto nopython

:havepy
"%PY%" -c "import sys; sys.exit(0 if sys.version_info >= (3, 10) and sys.maxsize > 2**32 else 1)"
if errorlevel 1 goto nopython
"%PY%" -X utf8 "%~dp0windows_setup.py" --src "%~dp0.." --root "%ROOT%" %*
if errorlevel 1 goto failed
echo.
echo Installation finished. Start CATRINA from the icon on the desktop or in the Start menu.
goto end

:download
rem  %1 url, %2 destination: curl.exe (Windows 10 1803+), then PowerShell, then BITS
if exist "%~2" del /q "%~2"
curl.exe -L --fail --retry 3 --silent --show-error -o "%~2" "%~1" 2>>"%LOG%"
if exist "%~2" goto :eof
powershell -NoProfile -ExecutionPolicy Bypass -Command "try { [Net.ServicePointManager]::SecurityProtocol = 3072 } catch {}; Invoke-WebRequest -UseBasicParsing -Uri '%~1' -OutFile '%~2'" 2>>"%LOG%"
if exist "%~2" goto :eof
bitsadmin /transfer catrina /download /priority normal "%~1" "%~2" >>"%LOG%" 2>&1
goto :eof

:nopython
echo.
echo ERROR: Python could not be downloaded or installed.
echo        Check the internet connection (behind a proxy, first run in this window:
echo        set HTTPS_PROXY=http://proxy.address:port ) and try again.
echo        You can also install Python 3.12 (64-bit) from https://www.python.org yourself and run:
echo        "C:\path\to\python.exe" "%~dp0windows_setup.py" --src "%~dp0.."
goto failed

:notextracted
echo.
echo The installer cannot run from inside the ZIP file.
echo Right click the ZIP file, choose "Extract All...", open the extracted folder,
echo then open the "installer" folder and double click install_windows.bat again.
goto end

:failed
echo.
echo The installation did not finish. Please send this file to the developers:
echo   %LOG%
goto end

:end
echo.
pause
