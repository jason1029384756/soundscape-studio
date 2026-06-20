"""
backend/library.py
Manages the audio file library: add, delete, edit name/tags/duration,
persist metadata to JSON, and crop audio files.
"""
import os, json, uuid, shutil, time
import numpy as np
import soundfile as sf
import librosa

LIBRARY_DIR    = os.path.join("data", "library")
METADATA_FILE  = os.path.join("data", "library_meta.json")
AUDIO_EXTS     = {".wav", ".mp3", ".flac", ".ogg", ".aiff", ".m4a"}
TARGET_SR      = 44100


# ── Metadata helpers ───────────────────────────────────────────────────────────

def _load_meta() -> dict:
    if os.path.exists(METADATA_FILE):
        try:
            with open(METADATA_FILE, "r") as f:
                return json.load(f)
        except Exception:
            pass
    return {}


def _save_meta(meta: dict):
    os.makedirs(os.path.dirname(METADATA_FILE), exist_ok=True)
    with open(METADATA_FILE, "w") as f:
        json.dump(meta, f, indent=2)


# ── Audio info ─────────────────────────────────────────────────────────────────

def _get_duration(path: str) -> float:
    try:
        y, sr = librosa.load(path, sr=None, mono=True)
        return round(float(librosa.get_duration(y=y, sr=sr)), 3)
    except Exception:
        return 0.0


# ── Public API ─────────────────────────────────────────────────────────────────

def get_all_files() -> list:
    """Return list of all library file metadata dicts, sorted by name."""
    meta = _load_meta()
    files = []
    for fid, info in meta.items():
        if os.path.exists(info.get("path", "")):
            files.append(info)
        else:
            # File missing — skip (stale entry)
            pass
    return sorted(files, key=lambda x: x.get("display_name", "").lower())


def add_file(uploaded_file, display_name: str = "", tags: list = None) -> dict:
    """
    Save an uploaded Streamlit file to the library.
    uploaded_file: Streamlit UploadedFile object.
    Returns the new metadata dict.
    """
    os.makedirs(LIBRARY_DIR, exist_ok=True)
    meta = _load_meta()

    # Generate unique ID and storage filename
    fid = str(uuid.uuid4())
    ext = os.path.splitext(uploaded_file.name)[1].lower()
    if ext not in AUDIO_EXTS:
        ext = ".wav"
    stored_name = f"{fid}{ext}"
    dest_path   = os.path.join(LIBRARY_DIR, stored_name)

    # Write file bytes to disk
    with open(dest_path, "wb") as f:
        f.write(uploaded_file.getbuffer())

    # Auto-convert to WAV for consistent processing
    wav_path = _ensure_wav(dest_path, fid)

    duration = _get_duration(wav_path)
    dname = display_name.strip() or os.path.splitext(uploaded_file.name)[0]
    tags  = [t.strip().lower() for t in (tags or []) if t.strip()]

    entry = {
        "id":           fid,
        "display_name": dname,
        "original_name": uploaded_file.name,
        "tags":         tags,
        "duration":     duration,
        "crop_start":   0.0,
        "crop_end":     duration,
        "path":         wav_path,
        "added":        time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    meta[fid] = entry
    _save_meta(meta)
    return entry


def _ensure_wav(path: str, fid: str) -> str:
    """If path is not WAV, convert it. Returns path to WAV file."""
    if path.lower().endswith(".wav"):
        return path
    wav_path = os.path.join(LIBRARY_DIR, f"{fid}.wav")
    try:
        y, sr = librosa.load(path, sr=TARGET_SR, mono=True)
        sf.write(wav_path, y, sr)
        os.remove(path)
    except Exception:
        wav_path = path  # fallback: keep original
    return wav_path


def delete_file(fid: str):
    """Remove a file from the library and from disk."""
    meta = _load_meta()
    entry = meta.pop(fid, None)
    if entry:
        for p in [entry.get("path"), entry.get("cropped_path")]:
            if p and os.path.exists(p):
                try:
                    os.remove(p)
                except Exception:
                    pass
    _save_meta(meta)


def update_file(fid: str, display_name: str = None, tags: list = None,
                crop_start: float = None, crop_end: float = None):
    """Edit metadata and optionally re-crop audio."""
    meta = _load_meta()
    if fid not in meta:
        return
    entry = meta[fid]

    if display_name is not None:
        entry["display_name"] = display_name.strip()
    if tags is not None:
        entry["tags"] = [t.strip().lower() for t in tags if t.strip()]
    if crop_start is not None:
        entry["crop_start"] = round(float(crop_start), 3)
    if crop_end is not None:
        entry["crop_end"] = round(float(crop_end), 3)

    # If crop changed, write a trimmed WAV and store its path
    cs = entry.get("crop_start", 0.0)
    ce = entry.get("crop_end",   entry.get("duration", 999))
    original = entry.get("path", "")
    if cs > 0 or ce < entry.get("duration", 999):
        cropped_path = os.path.join(LIBRARY_DIR, f"{fid}_crop.wav")
        try:
            y, sr = librosa.load(original, sr=TARGET_SR, mono=True,
                                 offset=cs, duration=ce - cs)
            sf.write(cropped_path, y, sr)
            entry["cropped_path"]     = cropped_path
            entry["effective_duration"] = round(ce - cs, 3)
        except Exception:
            pass
    else:
        entry.pop("cropped_path", None)
        entry["effective_duration"] = entry.get("duration", 0)

    meta[fid] = entry
    _save_meta(meta)
    return entry


def get_effective_path(entry: dict) -> str:
    """Return the cropped path if it exists and is valid, else the original."""
    cropped = entry.get("cropped_path")
    if cropped and os.path.exists(cropped):
        return cropped
    return entry.get("path", "")


def get_searchable_text(entry: dict) -> str:
    """Combine name + tags into a single string for matching."""
    parts = [entry.get("display_name", "")]
    parts += entry.get("tags", [])
    return " ".join(parts).lower()
