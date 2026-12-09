@echo off
setlocal
cd /d "%~dp0"
where python >nul 2>nul
if %errorlevel% equ 0 (
    set "PY_CMD=python"
) else if exist "C:\Users\%USERNAME%\AppData\Local\Programs\Python\Python312\python.exe" (
    set "PY_CMD=C:\Users\%USERNAME%\AppData\Local\Programs\Python\Python312\python.exe"
) else (
    echo [ERROR] Python 3.10+ not found in PATH.
    pause
    exit /b 1
)

"%PY_CMD%" -B -u "%~dp0scripts\launch.py" %*
set "RC=%errorlevel%"
if %RC% neq 0 (
    echo.
    echo [EXIT] Launcher exited with code %RC%.
    pause
)
exit /b %RC%
