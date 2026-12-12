@echo off
rem SenseVoiceSmall ASR launcher
rem Usage: start-asr.bat [port]
setlocal
set "HERE=%~dp0"

where pwsh >nul 2>nul
if %ERRORLEVEL%==0 (
  pwsh -NoLogo -ExecutionPolicy Bypass -File "%HERE%start-asr.ps1" %*
) else (
  powershell -NoLogo -ExecutionPolicy Bypass -File "%HERE%start-asr.ps1" %*
)

if errorlevel 1 pause
endlocal
