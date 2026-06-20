#!/usr/bin/env bash
set -e

echo ""
echo "╔══════════════════════════════════════╗"
echo "║   Soundscape Studio — Setup Script  ║"
echo "╚══════════════════════════════════════╝"
echo ""

# 1. Check Python
if ! command -v python3 &>/dev/null; then
  echo "ERROR: python3 not found. Install Python 3.10+ from https://python.org"
  exit 1
fi
PY=$(python3 --version)
echo "✓ Found $PY"

# 2. Create virtual environment
if [ ! -d "venv" ]; then
  echo "Creating virtual environment..."
  python3 -m venv venv
fi
source venv/bin/activate
echo "✓ Virtual environment active"

# 3. Upgrade pip
pip install --upgrade pip -q

# 4. Install requirements
echo "Installing Python packages (this may take a few minutes)..."
pip install -r requirements.txt -q
echo "✓ Packages installed"

# 5. spaCy model
echo "Downloading spaCy English model..."
python3 -m spacy download en_core_web_sm -q
echo "✓ spaCy model ready"

# 6. Create data directories
mkdir -p data/library data/generations data/embeddings
touch data/library/.gitkeep data/generations/.gitkeep
echo "✓ Data directories created"

# 7. Check ffmpeg (needed for MP3 export)
if command -v ffmpeg &>/dev/null; then
  echo "✓ ffmpeg found — MP3 export enabled"
else
  echo "⚠  ffmpeg not found — WAV export will work, MP3 will not."
  echo "   Install with: brew install ffmpeg  (Mac)  or  sudo apt install ffmpeg  (Ubuntu)"
fi

echo ""
echo "══════════════════════════════════════════"
echo "  Setup complete! Run the app with:"
echo ""
echo "    source venv/bin/activate"
echo "    streamlit run app.py"
echo ""
echo "  Then open http://localhost:8501 in your browser."
echo "══════════════════════════════════════════"
