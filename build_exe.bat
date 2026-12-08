@echo off
setlocal
cd /d "%~dp0"
echo ==== EranMatch exe builder ====
set MODE=--windowed
if /I "%1"=="debug" set MODE=--console

where py >nul 2>nul
if errorlevel 1 (
  echo Python not found. Install Python 3.12 from python.org and tick "Add python.exe to PATH".
  pause
  exit /b 1
)

if not exist venv\Scripts\python.exe (
  py -3.12 -m venv venv
  if not exist venv\Scripts\python.exe py -3.11 -m venv venv
  if not exist venv\Scripts\python.exe py -3.10 -m venv venv
)
if not exist venv\Scripts\python.exe (
  echo Could not create a virtual environment. Use Python 3.10, 3.11 or 3.12.
  pause
  exit /b 1
)

call venv\Scripts\activate.bat
python -m pip install --upgrade pip
pip install -r requirements.txt pyinstaller
if errorlevel 1 (
  echo pip install failed. Send me the red error text.
  pause
  exit /b 1
)

if not exist models mkdir models
if not exist models\u2net_human_seg.onnx (
  echo Downloading the AI segmentation model once ^(about 170 MB^)...
  python -c "import segment; segment._download()"
  if errorlevel 1 (
    echo Model download failed. Check the internet connection and run again.
    pause
    exit /b 1
  )
)

pyinstaller --noconfirm --clean --name EranMatch --onedir %MODE% ^
  --collect-all mediapipe --collect-all onnxruntime ^
  --add-data "models;models" eranmatch.py
if errorlevel 1 (
  echo Build failed. Run  build_exe.bat debug  and send me the error text.
  pause
  exit /b 1
)

echo.
echo DONE.  Your app is in:  dist\EranMatch\EranMatch.exe
echo Copy or zip the whole dist\EranMatch folder to move it to another PC.
pause
