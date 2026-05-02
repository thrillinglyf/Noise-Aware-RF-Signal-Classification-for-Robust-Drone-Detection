@echo off
title RF-DRONE SURVEILLANCE CONSOLE
echo =======================================================
echo    LAUNCHING RF-DRONE C-UAS SURVEILLANCE CONSOLE
echo =======================================================
echo.

:: Navigate to dashboard directory
cd /d "%~dp0dashboard"

:: Open the browser automatically after 2 seconds
start "" http://localhost:5000

:: Start the Python Dashboard
"C:\Users\paven\AppData\Local\Programs\Python\Python313\python.exe" app.py

pause
