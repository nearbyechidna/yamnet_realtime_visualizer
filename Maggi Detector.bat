@echo off
set APPDIR=C:\Users\Eduardo\yamnet_realtime_visualizer
cd /d "%APPDIR%"

call "%APPDIR%\venv\Scripts\activate.bat"

set TF_USE_LEGACY_KERAS=1

start "" cmd /c "timeout /t 5 /nobreak >nul & start http://localhost:8501"

"%APPDIR%\venv\Scripts\streamlit.exe" run "%APPDIR%\realtime_YAMNET_ntfy_eventlog_v2.py" --server.headless true --browser.gatherUsageStats false

pause