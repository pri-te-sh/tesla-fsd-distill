@echo off
setlocal
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0run_sim.ps1" %*
if errorlevel 1 pause
