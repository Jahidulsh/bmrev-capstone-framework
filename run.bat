@echo off
title BMRev
cd /d "%~dp0"
where py >nul 2>nul
if errorlevel 1 (
  echo Python is not installed. Get it from https://www.python.org and tick "Add to PATH".
  pause
  exit /b 1
)
if not exist venv\Scripts\python.exe (
  echo First start: creating the Python environment...
  py -m venv venv
)
if not exist venv\installed.txt (
  echo First start: installing packages. This is a large download and needs internet...
  venv\Scripts\python.exe -m pip install -r requirements.txt
  if errorlevel 1 (
    echo Package install failed. Check your internet and run this file again.
    pause
    exit /b 1
  )
  echo done> venv\installed.txt
)
venv\Scripts\python.exe main.py %*
pause
