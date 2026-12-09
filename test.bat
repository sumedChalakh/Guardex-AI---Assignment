@echo off
setlocal
if not exist ".venv\Scripts\python.exe" (
    echo [ERROR] .venv not found. Please run setup.bat first.
    exit /b 1
)
call ".venv\Scripts\activate.bat"
python -m pytest tests -v %*
endlocal
