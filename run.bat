@echo off
cd /d "%~dp0"
where py >nul 2>&1 && set "PYTHON314=py -3.14" || set "PYTHON314=python"
where py >nul 2>&1 || where python >nul 2>&1 || goto :err
if not exist .venv\Scripts\python.exe goto :create
.venv\Scripts\python.exe -c "import sys; raise SystemExit(0 if sys.version_info[:2] == (3, 14) else 1)" || goto :recreate
goto :launch
:recreate
rmdir /s /q .venv || goto :err
:create
echo Creating virtual environment with Python 3.14...
%PYTHON314% -m venv .venv || goto :err
.venv\Scripts\python.exe -c "import sys; raise SystemExit(0 if sys.version_info[:2] == (3, 14) else 1)" || goto :err
.venv\Scripts\python.exe -m pip install -r requirements.txt || goto :err
:launch
start "" .venv\Scripts\pythonw.exe -m studio
goto :eof
:err
echo Setup failed. Install Python 3.14, or see the message above.
pause
