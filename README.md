# 🎧 Soundscape Studio

Generate environmental soundscapes from text descriptions using three different
retrieval pipelines: fuzzy matching, semantic embeddings, and CLAP cross-modal AI.

---

## What This Does

You describe a scene in words ("heavy rain with distant thunder and footsteps"),
the system finds matching sounds in your library, classifies them into roles
(background ambience, foreground sounds, accent events), places them on a timeline,
applies spatial effects (panning, reverb), and mixes them into a downloadable WAV.

---

## Folder Structure

```
soundscape_studio/
├── app.py                  ← main Streamlit app (run this)
├── requirements.txt        ← Python packages needed
├── setup.sh                ← one-click setup for Mac / Linux
├── setup.bat               ← one-click setup for Windows
├── backend/
│   ├── library.py          ← audio file management
│   ├── pipelines.py        ← fuzzy / sentence / CLAP retrieval
│   └── audio_engine.py     ← K-means, timeline, mixing, export
└── data/                   ← created automatically on first run
    ├── library/            ← your uploaded audio files
    └── generations/        ← exported soundscape WAVs
```

---

## STEP-BY-STEP: Running Locally

### Prerequisites

| What | Where to get it |
|------|----------------|
| Python 3.10 or 3.11 | https://www.python.org/downloads/ |
| Git (optional) | https://git-scm.com/downloads |
| ffmpeg (for MP3 export) | https://ffmpeg.org/download.html or `brew install ffmpeg` |

---

### Mac / Linux

**Step 1 — Open Terminal**

On Mac: press `⌘ + Space`, type `Terminal`, press Enter.

**Step 2 — Navigate to the project folder**

```bash
cd /path/to/soundscape_studio
```

Replace `/path/to/soundscape_studio` with the actual path.
Example: `cd ~/Downloads/soundscape_studio`

**Step 3 — Run the setup script (one time only)**

```bash
chmod +x setup.sh
./setup.sh
```

This creates a virtual environment, installs all packages, and downloads the
spaCy English language model. It takes 2–5 minutes depending on your internet speed.

**Step 4 — Activate the virtual environment (every time you open a new terminal)**

```bash
source venv/bin/activate
```

You will see `(venv)` at the start of your terminal prompt. This means it worked.

**Step 5 — Start the app**

```bash
streamlit run app.py
```

**Step 6 — Open your browser**

Streamlit will print something like:

```
  Local URL: http://localhost:8501
```

Open that URL in Chrome, Firefox, or Safari.

---

### Windows

**Step 1 — Open Command Prompt**

Press `Windows key + R`, type `cmd`, press Enter.

**Step 2 — Navigate to the project folder**

```
cd C:\Users\YourName\Downloads\soundscape_studio
```

**Step 3 — Run the setup script (one time only)**

Double-click `setup.bat` in File Explorer, or run in Command Prompt:

```
setup.bat
```

**Step 4 — Activate the virtual environment (every time)**

```
venv\Scripts\activate
```

**Step 5 — Start the app**

```
streamlit run app.py
```

**Step 6 — Open http://localhost:8501 in your browser.**

---

### Common errors and fixes

| Error message | What it means | Fix |
|---|---|---|
| `python: command not found` | Python not installed or not on PATH | Re-install Python and tick "Add to PATH" |
| `No module named streamlit` | Forgot to activate venv | Run `source venv/bin/activate` (Mac) or `venv\Scripts\activate` (Windows) |
| `ModuleNotFoundError: No module named 'librosa'` | Requirements not installed | Run `pip install -r requirements.txt` |
| `OSError: [Errno 2] No such file or directory: 'ffmpeg'` | ffmpeg missing | Install ffmpeg (WAV export still works without it) |
| `Error loading model 'en_core_web_sm'` | spaCy model not downloaded | Run `python -m spacy download en_core_web_sm` |
| Port 8501 in use | Another Streamlit is running | Run `streamlit run app.py --server.port 8502` |

---

## STEP-BY-STEP: Running on Google Colab

**Step 1 — Mount Google Drive**

```python
from google.colab import drive
drive.mount('/content/drive')
```

**Step 2 — Upload the project files to Google Drive**

Place this entire `soundscape_studio/` folder inside your Google Drive.

**Step 3 — Install dependencies in Colab**

```python
import os, sys
PROJECT = "/content/drive/MyDrive/soundscape_studio"
sys.path.insert(0, PROJECT)
os.chdir(PROJECT)

!pip install -q streamlit librosa soundfile scikit-learn rapidfuzz \
             sentence-transformers pydub pedalboard spacy \
             torch torchaudio faiss-cpu
!pip install -q torch torchaudio --index-url https://download.pytorch.org/whl/cu121
!python -m spacy download en_core_web_sm -q
```

**Step 4 — Start the app with a public URL (Cloudflare tunnel, no account needed)**

```python
import subprocess, threading, time, re
import nest_asyncio, uvicorn

!wget -q https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 -O /content/cloudflared
!chmod +x /content/cloudflared

# Run streamlit in background
proc = subprocess.Popen(
    ["streamlit", "run", "app.py",
     "--server.port", "8501",
     "--server.headless", "true"],
    cwd=PROJECT,
)
time.sleep(5)

# Open tunnel
cf = subprocess.Popen(
    ["/content/cloudflared", "tunnel", "--url", "http://localhost:8501"],
    stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
)
for line in cf.stdout:
    print(line, end="")
    if "trycloudflare.com" in line:
        url = re.search(r"https://[a-z0-9\-]+\.trycloudflare\.com", line)
        if url:
            print(f"\n\n  ➜  Open this URL: {url.group(0)}\n")
            break
```

---

## How to Use It

### 1. Upload audio files to your library

Click **Library** in the navigation bar. Upload WAV, MP3, FLAC, OGG, AIFF, or M4A files.
Give each file a descriptive name and tags (e.g. "Heavy Rain" with tags `rain, water, storm`).
Good tags directly improve retrieval quality for the Fuzzy pipeline.

### 2. Generate a soundscape

Go back to **Home**. Type a scene description such as:

> *"Peaceful forest at dawn with birdsong and a gentle stream"*

Choose a pipeline:
- **Rudimentary (Fuzzy)**: fast, works offline, matches file names and tags literally
- **Intermediate (Semantic)**: understands synonyms and related concepts
- **Advanced (CLAP)**: directly matches text meaning to audio content — most accurate

Click **Generate Soundscape**.

### 3. Listen, download, and edit

On the generation page you can:
- Play back the full mix with the audio player (scrub bar built in)
- Download as WAV or MP3
- Edit the prompt and regenerate
- Open the **Track Editor** to adjust per-track volume, pan, reverb, and start time
- Click **Re-render** to hear your edits

### 4. Find saved soundscapes

Click **Saved** to see all your previous generations. Each can be played,
downloaded, or deleted.

---

## Enabling CLAP (Advanced Pipeline)

CLAP requires an extra install. Choose ONE of these and uncomment it in `requirements.txt`:

```
msclap        ← Microsoft CLAP (recommended, easier install)
laion-clap    ← LAION CLAP (alternative)
```

Then run:

```bash
pip install msclap
```

On first use, CLAP downloads ~1 GB of model weights. This is cached after the first run.
If your computer has less than 8 GB RAM, CLAP may be slow — use the Intermediate pipeline instead.

---

## Tips for Best Results

- Upload at least 10–20 diverse audio files before generating
- Use descriptive file names: "Heavy Rain Rooftop" beats "audio_01"
- Add multiple tags per file: `rain, water, storm, heavy, wet`
- For the Fuzzy pipeline, tags matter most
- For Semantic/CLAP, the file content matters more — the model hears the audio
- Longer files (>10s) get classified as Background (looped)
- Short files (<3s) get classified as Accent (sparse, one-shot)
- Use the Track Editor to fine-tune placement and reverb after generation
