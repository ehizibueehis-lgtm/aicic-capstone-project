@echo off
cd /d "%~dp0"
set STREAMLIT_BROWSER_GATHER_USAGE_STATS=false
start "AICIC FastAPI Backend" cmd /k "python -m uvicorn api.main:app --reload"
timeout /t 3 /nobreak >nul
start "AICIC Streamlit Portal" cmd /k "python -m streamlit run app/dashboard.py"