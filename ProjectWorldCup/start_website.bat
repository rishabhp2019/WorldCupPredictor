@echo off
REM Launches the World Cup 2026 prediction dashboard.
REM Double-click this file, then open http://127.0.0.1:5000 in your browser.
cd /d "%~dp0"
pip install flask >nul 2>&1
echo Starting World Cup 2026 dashboard at http://127.0.0.1:5000
echo Press Ctrl+C in this window to stop the server.
python app.py
pause
