@echo off
setlocal enabledelayedexpansion

echo ============================================================
echo   Guardex AI - Conveyor Belt Monitoring System Setup
echo ============================================================

where python >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Python is not found in PATH. Please install Python 3.11 or 3.12.
    exit /b 1
)

python --version

if not exist ".venv" (
    echo [1/6] Creating isolated virtual environment in .venv ...
    python -m venv .venv
    if errorlevel 1 (
        echo [ERROR] Failed to create virtual environment.
        exit /b 1
    )
) else (
    echo [1/6] Reusing existing .venv virtual environment.
)

call ".venv\Scripts\activate.bat"
if errorlevel 1 (
    echo [ERROR] Failed to activate .venv.
    exit /b 1
)

echo [2/6] Upgrading pip ...
python -m pip install --upgrade pip

echo [3/6] Installing PyTorch (detecting NVIDIA GPU / CUDA)...
where nvidia-smi >nul 2>&1
if %errorlevel%==0 (
    echo NVIDIA GPU detected. Installing PyTorch with CUDA 12.4 support...
    pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
    if errorlevel 1 (
        echo [WARN] CUDA wheel install failed; falling back to default PyTorch CPU wheel.
        pip install torch torchvision
    )
) else (
    echo No NVIDIA GPU detected. Installing CPU PyTorch...
    pip install torch torchvision
)

echo [4/6] Installing project dependencies from requirements.txt ...
pip install -r requirements.txt
if errorlevel 1 (
    echo [ERROR] Dependency installation failed.
    exit /b 1
)

echo [5/6] Verifying CUDA/CPU runtime and downloading YOLO11n model ...
python -c "import torch; print('PyTorch:', torch.__version__, '| CUDA available:', torch.cuda.is_available())"
python scripts\download_model.py
if errorlevel 1 (
    echo [ERROR] Model download/verification failed.
    exit /b 1
)

echo [6/6] Generating synthetic test videos and running health check tests ...
python scripts\generate_synthetic_data.py
python -m pytest tests -v

echo ============================================================
echo   Setup complete! Run run.bat to launch the dashboard.
echo ============================================================
endlocal
