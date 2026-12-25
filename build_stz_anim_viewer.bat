@echo off
cd /d "%~dp0"
python -m pip install -r requirements.txt pyinstaller
python -m PyInstaller --noconsole --onefile --name SASR_StzAnimViewer stz_anim_viewer.py
echo.
echo Done. Your program is dist\SASR_StzAnimViewer.exe
pause
