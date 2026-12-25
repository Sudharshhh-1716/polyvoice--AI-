@echo off
cd /d "%~dp0backend"
if not exist ".venv\Scripts\python.exe" (
    echo Creating Python 3.13 virtual environment...
    py -3.13 -m venv .venv
)
call ".venv\Scripts\activate.bat"
echo Installing/verifying dependencies...
pip install -r requirements-dev.txt
echo.
echo Your PC IPv4 addresses (use one of these instead of 127.0.0.1 on your phone):
ipconfig | findstr /i "IPv4"
echo.
echo Starting PolyVoice AI on http://0.0.0.0:8000/
python -m uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
pause
