@echo off
cd /d "%~dp0"
where py >nul 2>nul && (py -3 stream_viewer.py) || (python stream_viewer.py)
pause
