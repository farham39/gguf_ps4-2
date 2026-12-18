@echo off
rem Starts the demo server on Windows (fake replies, same UI + API as the PS4 app)
cd /d "%~dp0"
python scripts\mock_server.py
pause
