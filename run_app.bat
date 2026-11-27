@echo off
title CardioGuard Web Application Launcher
cd /d "%~dp0"
powershell -ExecutionPolicy Bypass -File "%~dp0start_webapp.ps1"
pause
