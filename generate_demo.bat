@echo off
setlocal
if not exist ".venv\Scripts\python.exe" (
    echo [ERROR] .venv not found. Please run setup.bat first.
    exit /b 1
)
call ".venv\Scripts\activate.bat"
echo Generating synthetic scenarios...
python scripts\generate_synthetic_data.py
if errorlevel 1 exit /b 1

echo Recording annotated Guardex demo video and sample screenshots...
python main.py --source data\synthetic\scenario_1_normal.mp4 --output outputs\videos\guardex_demo.mp4 --screenshots outputs\screenshots
if errorlevel 1 exit /b 1

echo Running evaluation benchmark...
python scripts\benchmark.py
endlocal
