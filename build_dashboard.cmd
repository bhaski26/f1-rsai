@echo off
setlocal
cd /d "%~dp0"

where npm >nul 2>&1

if errorlevel 1 (
    echo Node.js and npm are required.
    exit /b 1
)

if not exist "frontend\node_modules" (
    echo Frontend dependencies are missing.
    echo Run npm --prefix frontend ci
    exit /b 1
)

call npm --prefix frontend run build

exit /b %errorlevel%
