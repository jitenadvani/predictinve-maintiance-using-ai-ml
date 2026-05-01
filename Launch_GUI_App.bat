@echo off
setlocal

cd /d "%~dp0"

set "ENV_NAME=ml_env"
set "CONDA_CMD="
set "CONDA_IS_BAT=0"

where conda.exe >nul 2>&1
if not errorlevel 1 (
    for /f "delims=" %%I in ('where conda.exe') do (
        if not defined CONDA_CMD set "CONDA_CMD=%%I"
    )
)

if exist "%UserProfile%\anaconda3\Scripts\conda.exe" set "CONDA_CMD=%UserProfile%\anaconda3\Scripts\conda.exe"
if not defined CONDA_CMD if exist "%UserProfile%\miniconda3\Scripts\conda.exe" set "CONDA_CMD=%UserProfile%\miniconda3\Scripts\conda.exe"

if not defined CONDA_CMD (
    where conda.bat >nul 2>&1
    if not errorlevel 1 (
        for /f "delims=" %%I in ('where conda.bat') do (
            if not defined CONDA_CMD (
                set "CONDA_CMD=%%I"
                set "CONDA_IS_BAT=1"
            )
        )
    )
)

if not defined CONDA_CMD (
    echo [ERROR] Conda executable was not found.
    echo Install Anaconda/Miniconda or add conda to PATH, then retry.
    pause
    exit /b 1
)

if not exist "%~dp0desktop_gui_launcher.py" (
    echo [ERROR] desktop_gui_launcher.py not found.
    echo Expected file:
    echo %~dp0desktop_gui_launcher.py
    pause
    exit /b 1
)

echo Launching Desktop GUI application using conda environment: %ENV_NAME%
if "%CONDA_IS_BAT%"=="1" (
    call "%CONDA_CMD%" run -n %ENV_NAME% python "%~dp0desktop_gui_launcher.py"
) else (
    "%CONDA_CMD%" run -n %ENV_NAME% python "%~dp0desktop_gui_launcher.py"
)

if errorlevel 1 (
    echo.
    echo [ERROR] Desktop GUI launch failed in environment %ENV_NAME%.
    echo Verify the environment exists and has dependencies installed:
    echo   conda create -n %ENV_NAME% python=3.10 -y
    echo   conda run -n %ENV_NAME% pip install -r requirements.txt
    pause
    exit /b 1
)

endlocal
exit /b 0
