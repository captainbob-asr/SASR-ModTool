@echo off
cd /d "%~dp0"
python sasr_track_studio.py %*
if errorlevel 1 pause
