@echo off
title AgriSight Rover Mission Control
echo ===================================================
echo   Starting AgriSight Rover Mission Control Setup
echo ===================================================

:: Check for Python
python --version >nul 2>&1
if %errorlevel% neq 0 (
    echo [ERROR] Python is not installed or not in PATH.
    echo Please install Python 3.10+ from python.org and check "Add Python to PATH".
    pause
    exit /b
)

:: Create Virtual Environment if missing
if not exist "venv" (
    echo [1/3] Creating virtual environment (venv)...
    python -m venv venv
)

:: Activate Virtual Environment
call venv\Scripts\activate.bat

:: Install / Update Dependencies
echo [2/3] Checking and installing dependencies...
python -m pip install --upgrade pip >nul 2>&1
pip install -r requirements.txt

:: Launch Application
echo [3/3] Launching Mission Control...
echo Opening Dashboard at http://localhost:5000
start http://localhost:5000
python app.py

pause