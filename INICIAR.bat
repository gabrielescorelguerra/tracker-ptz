@echo off
cd /d "%~dp0"
set "PYW=%LOCALAPPDATA%\ptz-tracker\venv\Scripts\pythonw.exe"
if not exist "%PYW%" (
  echo Rode o INSTALAR.bat primeiro.
  pause
  exit /b 1
)
start "" "%PYW%" -m ptztrack %*
