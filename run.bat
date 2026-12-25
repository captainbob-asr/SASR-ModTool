@echo off
cd /d "%~dp0"
python -m pip install -r requirements.txt
start "" pythonw sasr_modtool.py
