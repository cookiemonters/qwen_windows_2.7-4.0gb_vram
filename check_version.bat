@echo off
cd /d "%~dp0"
python -m pip show lookatmyquant > version_check.log 2>&1
python -c "import runtime_cuda.qwen4 as q; print('DOC:', q.__doc__)" >> version_check.log 2>&1
