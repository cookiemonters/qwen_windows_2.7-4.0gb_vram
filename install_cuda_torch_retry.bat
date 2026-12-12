@echo off
cd /d "%~dp0"
set LOG=install_cuda_torch.log
echo ==== RETRY %date% %time% >> %LOG%
powershell -NoProfile -Command "$c=(Get-PSDrive C).Free/1GB; $p=(python -m pip cache dir); $s=0; if (Test-Path $p) { $s=(Get-ChildItem $p -Recurse -File -ErrorAction SilentlyContinue | Measure-Object Length -Sum).Sum/1GB }; 'C: free GB: {0:N1}  pip cache GB: {1:N1} ({2})' -f $c,$s,$p" >> %LOG% 2>&1
for /f %%f in ('powershell -NoProfile -Command "[int]((Get-PSDrive C).Free/1GB)"') do set CFREE=%%f
if %CFREE% LSS 7 (
  echo C: has only %CFREE% GB free - need at least 7 GB. >> %LOG%
  echo ==== ABORTED >> %LOG%
  echo C: has only %CFREE% GB free. The CUDA PyTorch install needs at least 7 GB on C:.
  pause
  exit /b 1
)
set TEMP=%~dp0_piptmp
set TMP=%~dp0_piptmp
echo Installing torch 2.14.0 CUDA 13.0 build...
python -m pip install --force-reinstall --no-deps "torch==2.14.0" --index-url https://download.pytorch.org/whl/cu130 >> %LOG% 2>&1
python -c "import torch; print('torch', torch.__version__, '| cuda available:', torch.cuda.is_available(), '|', torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')" >> %LOG% 2>&1
echo ==== INSTALL DONE >> %LOG%
python -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)"
if errorlevel 1 (
  echo PyTorch still cannot see the GPU - not running the test. See install_cuda_torch.log.
  pause
  exit /b 1
)
echo Running the GPU test prompt...
call run_test_prompt.bat
