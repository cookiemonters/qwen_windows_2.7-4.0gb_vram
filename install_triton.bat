@echo off
cd /d "%~dp0"
set LOG=install_triton.log
set TEMP=%~dp0_piptmp
set TMP=%~dp0_piptmp
echo ==== %date% %time% > %LOG%
echo Installing triton-windows 3.8.0.post29 (matches torch 2.14)...
python -m pip install "triton-windows==3.8.0.post29" >> %LOG% 2>&1
python -c "import triton, torch; print('triton', triton.__version__, '| torch', torch.__version__, '| cuda', torch.cuda.is_available())" >> %LOG% 2>&1
if errorlevel 1 (
  echo triton did not install correctly - see install_triton.log
  echo ==== FAILED >> %LOG%
  pause
  exit /b 1
)
echo ==== INSTALL DONE >> %LOG%
echo Running the GPU test prompt...
call run_test_prompt.bat
