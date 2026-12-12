@echo off
cd /d "%~dp0"
python -c "import torch,sys; print('torch', torch.__version__, '| cuda build:', torch.version.cuda, '| cuda available:', torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'no GPU visible to torch')" > torch_check.log 2>&1
python -m pip show triton triton-windows >> torch_check.log 2>&1
