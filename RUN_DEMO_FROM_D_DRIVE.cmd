@echo off
setlocal

cd /d "%~dp0"

set "DEMO_CACHE=%~dp0.runtime_cache"
set "HF_HOME=%DEMO_CACHE%\huggingface"
set "TRANSFORMERS_CACHE=%DEMO_CACHE%\huggingface\transformers"
set "TORCH_HOME=%DEMO_CACHE%\torch"
set "TEMP=%DEMO_CACHE%\temp"
set "TMP=%DEMO_CACHE%\temp"
set "HF_HUB_OFFLINE=1"
set "TRANSFORMERS_OFFLINE=1"
set "TOKENIZERS_PARALLELISM=false"
set "PYTHONNOUSERSITE=1"

if not exist "%HF_HOME%" mkdir "%HF_HOME%"
if not exist "%TRANSFORMERS_CACHE%" mkdir "%TRANSFORMERS_CACHE%"
if not exist "%TORCH_HOME%" mkdir "%TORCH_HOME%"
if not exist "%TEMP%" mkdir "%TEMP%"

if not exist "%~dp0.venv\Scripts\python.exe" (
    echo ERROR: D-drive Python environment not found at:
    echo %~dp0.venv\Scripts\python.exe
    pause
    exit /b 1
)

echo Starting the thesis demo from D drive...
echo Project: %~dp0
echo Runtime cache: %DEMO_CACHE%
echo Browser URL: http://127.0.0.1:8501

"%~dp0.venv\Scripts\python.exe" -m streamlit run "%~dp0app_upgrade.py" --server.port 8501 --server.headless false --server.fileWatcherType none --browser.gatherUsageStats false

endlocal
