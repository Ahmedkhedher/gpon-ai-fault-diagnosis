@echo off
title GPON AI Fault Diagnosis - Showcase Command Center
cd /d "%~dp0"
if exist "%LOCALAPPDATA%\Programs\Python\Python311\python.exe" (
    "%LOCALAPPDATA%\Programs\Python\Python311\python.exe" run_showcase.py
) else (
    python run_showcase.py
)
pause
