@echo off
rem Asks which runtime (GPU-memory setting) to use, then starts the chat. See README section 6.
cd /d "%~dp0"
set HF_HUB_OFFLINE=1
set PYTHONIOENCODING=utf-8
python chat_qwen.py --menu
pause
