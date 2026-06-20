@echo off
echo.
echo ============================================
echo   Soundscape Studio -- Setup Script
echo ============================================
echo.

where python >nul 2>nul
if %ERRORLEVEL% NEQ 0 (
    echo ERROR: Python not found.
    echo Install Python 3.10+ from https://www.python.org/downloads/
    echo Make sure to check "Add Python to PATH" during install.
    pause
    exit /b 1
)

for /f "tokens=*" %%v in ('python --version') do echo Found %%v

echo Creating virtual environment...
if not exist venv (
    python -m venv venv
)
call venv\Scripts\activate.bat
echo Virtual environment active.

echo Upgrading pip...
pip install --upgrade pip -q

echo Installing Python packages (this may take a few minutes)...
pip install -r requirements.txt -q
echo Packages installed.

echo Downloading spaCy English model...
python -m spacy download en_core_web_sm -q
echo spaCy model ready.

echo Creating data directories...
if not exist data\library mkdir data\library
if not exist data\generations mkdir data\generations
if not exist data\embeddings mkdir data\embeddings
echo Data directories created.

where ffmpeg >nul 2>nul
if %ERRORLEVEL% EQU 0 (
    echo ffmpeg found -- MP3 export enabled.
) else (
    echo WARNING: ffmpeg not found -- WAV export works, MP3 will not.
    echo Download from: https://ffmpeg.org/download.html
)

echo.
echo ============================================
echo   Setup complete! Run the app with:
echo.
echo     venv\Scripts\activate
echo     streamlit run app.py
echo.
echo   Then open http://localhost:8501 in your browser.
echo ============================================
pause
