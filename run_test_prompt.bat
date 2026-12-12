@echo off
cd /d "%~dp0"
set HF_HUB_OFFLINE=1
set PYTHONIOENCODING=utf-8
echo Running Qwen4 3.5GB test prompt... output goes to test_run.log
echo ==== %date% %time% > test_run.log
where python >> test_run.log 2>&1
python --version >> test_run.log 2>&1
nvidia-smi --query-gpu=name,memory.total,memory.used,driver_version --format=csv >> test_run.log 2>&1
python -c "import runtime_cuda, runtime_mlx; print('lamq runtime OK:', runtime_cuda.__file__)" >> test_run.log 2>&1
echo ==== BUILD TOOLS >> test_run.log
echo CUDA_PATH=%CUDA_PATH% >> test_run.log
where nvcc >> test_run.log 2>&1
"%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe" -latest -products * -property displayName >> test_run.log 2>&1
echo ==== GENERATE >> test_run.log
python run_lamq_windows.py generate "%~dp0qwen4-35b-a3b-3.5gb" --no-mtp --max-tokens 400 -p "What is 17 times 23? Show your working briefly." >> test_run.log 2>&1
echo ==== EXIT %errorlevel% >> test_run.log
type test_run.log
pause
