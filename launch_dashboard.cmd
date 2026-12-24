@echo off
setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo Python virtual environment not found.
    exit /b 1
)

if not exist "frontend\dist\index.html" (
    echo Compiled frontend not found.
    echo Run build_dashboard.cmd first.
    exit /b 1
)

".venv\Scripts\python.exe" -m f1_rsai.dashboard.dashboard_server --config "config/dashboard.example.toml" --demo %*

exit /b %errorlevel%
