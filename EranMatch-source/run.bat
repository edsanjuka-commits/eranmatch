@echo off
cd /d "%~dp0"
if not exist venv\Scripts\python.exe (
  py -3.12 -m venv venv
  if not exist venv\Scripts\python.exe py -3.11 -m venv venv
  if not exist venv\Scripts\python.exe py -3.10 -m venv venv
  call venv\Scripts\activate.bat
  python -m pip install --upgrade pip
  pip install -r requirements.txt
) else (
  call venv\Scripts\activate.bat
)
python eranmatch.py
pause
