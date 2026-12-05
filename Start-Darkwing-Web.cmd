@echo off
setlocal
set "ROOT=%~dp0"
set "PYTHONPATH=%ROOT%;%PYTHONPATH%"

if exist "%ROOT%.venv\Scripts\python.exe" (
    "%ROOT%.venv\Scripts\python.exe" -m darkwing.cli.main --web %*
    exit /b %errorlevel%
)

python -m darkwing.cli.main --web %*
exit /b %errorlevel%
