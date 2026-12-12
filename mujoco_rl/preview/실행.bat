@echo off
setlocal
cd /d "%~dp0" || goto failed
if not exist "replay.html" goto failed
set "browser=%ProgramFiles%\Google\Chrome\Application\chrome.exe"
if not exist "%browser%" set "browser=%ProgramFiles(x86)%\Microsoft\Edge\Application\msedge.exe"
if not exist "%browser%" goto failed
set "page=%~dp0replay.html"
start "" /belownormal "%browser%" --disable-gpu --disable-background-networking --disable-extensions --no-first-run --no-default-browser-check --user-data-dir="%~dp0viewer-profile" --app="file:///%page:\=/%"
if errorlevel 1 goto failed
exit /b 0
:failed
echo Could not open replay.html. Check Chrome or Edge.
pause
exit /b 1
