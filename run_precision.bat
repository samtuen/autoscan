@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0"

set "PYTHON_EXE=D:\CodingEnvironment\python3.11\python.exe"

echo ============================================================
echo Precision OCR Launcher
echo ============================================================
echo Script Dir: %~dp0
echo Python: %PYTHON_EXE%
echo.

if not exist "%PYTHON_EXE%" (
    echo [ERROR] Python not found: %PYTHON_EXE%
    echo Please update run_precision.bat to the correct interpreter path.
    echo.
    pause
    exit /b 1
)

"%PYTHON_EXE%" "%~dp0bill_classifier_precision.py"
set "EXIT_CODE=%ERRORLEVEL%"

echo.
echo ============================================================
if "%EXIT_CODE%"=="0" (
    echo Finished
) else (
    echo [ERROR] Failed with exit code: %EXIT_CODE%
)
echo ============================================================
pause
exit /b %EXIT_CODE%
