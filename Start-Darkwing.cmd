@echo off
setlocal
set "ROOT=%~dp0"
set "PYTHONPATH=%ROOT%;%PYTHONPATH%"

set "PY_EXE=python"
if defined DARKWING_PYTHON (
    set "PY_EXE=%DARKWING_PYTHON%"
) else if exist "%ROOT%.venv\Scripts\python.exe" (
    set "PY_EXE=%ROOT%.venv\Scripts\python.exe"
)

"%PY_EXE%" -m darkwing.cli.main %*
exit /b %errorlevel%
