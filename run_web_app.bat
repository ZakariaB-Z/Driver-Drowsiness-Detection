@echo off
setlocal
cd /d "%~dp0"

set "PY_EXE="
if defined CONDA_PREFIX if exist "%CONDA_PREFIX%\python.exe" (
    echo "%CONDA_PREFIX%" | findstr /I "drowsiness-detection" >nul && set "PY_EXE=%CONDA_PREFIX%\python.exe"
)
if not defined PY_EXE if exist "%USERPROFILE%\anaconda3\envs\drowsiness-detection\python.exe" set "PY_EXE=%USERPROFILE%\anaconda3\envs\drowsiness-detection\python.exe"
if not defined PY_EXE if exist "%USERPROFILE%\miniconda3\envs\drowsiness-detection\python.exe" set "PY_EXE=%USERPROFILE%\miniconda3\envs\drowsiness-detection\python.exe"
if not defined PY_EXE for /f "delims=" %%i in ('where python 2^>nul') do if not defined PY_EXE set "PY_EXE=%%i"

if not defined PY_EXE (
    echo [ERROR] Could not locate the drowsiness-detection Conda environment Python.
    pause
    exit /b 1
)

echo Launching Drowsiness Detection Web Cockpit at http://127.0.0.1:8000 ...
start "" http://127.0.0.1:8000
"%PY_EXE%" -m uvicorn web.app:app --host 127.0.0.1 --port 8000
endlocal
