@echo off
rem Double-click to open the AI Analyst in your browser.
cd /d "%~dp0"
.venv\Scripts\python.exe ui\app.py
pause
