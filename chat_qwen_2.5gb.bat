@echo off
rem Chat with the lowest GPU-memory setting: about 2.7 GiB of VRAM at peak, ~17-18 tok/s answers,
rem ~185 tok/s prompts; keeps ~9.1 GB of system RAM locked while running. See README section 6.
cd /d "%~dp0"
set HF_HUB_OFFLINE=1
set PYTHONIOENCODING=utf-8
set LAMQ_VRAM_GB=2.5
python chat_qwen.py
pause
