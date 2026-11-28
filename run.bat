@echo off
cd /d "%~dp0"
call venv\Scripts\activate.bat
set TF_USE_LEGACY_KERAS=1
python -m streamlit run realtime_YAMNET_ntfy_eventlog_v2.py --server.headless true --browser.gatherUsageStats false
pause
