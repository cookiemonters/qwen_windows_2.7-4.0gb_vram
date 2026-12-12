@echo off
cd /d "%~dp0"
set LOG=install_cuda_torch.log
echo ==== %date% %time% > %LOG%
for /f "tokens=1 delims=." %%v in ('nvidia-smi --query-gpu=driver_version --format=csv^,noheader') do set DRV=%%v
echo NVIDIA driver major version: %DRV% >> %LOG%
if %DRV% LSS 580 (
  echo Driver %DRV% is older than 580 - update the NVIDIA driver first. >> %LOG%
  echo Driver %DRV% is older than 580 - update the NVIDIA driver first, then run this again.
  echo ==== ABORTED >> %LOG%
  pause
  exit /b 1
)
echo Stopping the earlier CPU test run...
powershell -NoProfile -Command "Get-CimInstance Win32_Process -Filter \"Name like 'python%%'\" | ? { $_.CommandLine -like '*run_lamq_windows.py*' } | % { Stop-Process -Id $_.ProcessId -Force; \"stopped $($_.ProcessId)\" }" >> %LOG% 2>&1
echo Installing torch 2.14.0 CUDA 13.0 build (about 2 GB)...
python -m pip install --force-reinstall --no-deps "torch==2.14.0" --index-url https://download.pytorch.org/whl/cu130 >> %LOG% 2>&1
python -c "import torch; print('torch', torch.__version__, '| cuda available:', torch.cuda.is_available(), '|', torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')" >> %LOG% 2>&1
echo ==== INSTALL DONE >> %LOG%
echo Running the GPU test prompt...
call run_test_prompt.bat
