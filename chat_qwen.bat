@echo off
cd /d "%~dp0"
set HF_HUB_OFFLINE=1
set PYTHONIOENCODING=utf-8
python chat_qwen.py
pause
