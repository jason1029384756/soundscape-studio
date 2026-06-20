"""
backend/audio_engine.py
Full audio processing chain:
  retrieved clips → feature extraction → K-means roles →
  timeline scheduling → spatial FX (pan / reverb / distance) →
  stereo mix render → WAV / MP3 export
"""
from __future__ import annotations
import os, uuid, random, json, time
import numpy as np
import librosa
import soundfile as sf
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from scipy.signal import butter, lfilter

from backend.library import get_effective_path

GENS_DIR    = os.path.join("data", "generations")
GENS_META   = os.path.join("data", "generations_meta.json")
TARGET_SR   = 44100
SCENE_DUR   = 30.0          # seconds — default scene length


# ══════════════════════════════════════════════════════════════════
# FEATURE EXTRACTION
# ══════════════════════════════════════════════════════════════════

def extract_features(path: str) -> dict:
    """RMS, spectral centroid, ZCR, duration from a WAV file."""
    try:
        y, sr = librosa.load(path, sr=TARGET_SR, mono=True, duration=60.0)
        duration       = float(librosa.get_duration(y=y, sr=sr))
        rms            = float(np.sqrt(np.mean(y ** 2)))
        centroid       = float(np.mean(librosa.feature.spectral_centroid(y=y, sr=sr)))
        zcr            = float(np.mean(librosa.feature.zero_crossing_rate(y)))
        return dict(path=path, duration=duration, rms=rms,
                    spectral_centroid=centroid, zcr=zcr)
    except Exception:
        return dict(path=path, duration=5.0, rms=0.05,
                    spectral_centroid=2000.0, zcr=0.05)


# ══════════════════════════════════════════════════════════════════
# K-MEANS ROLE CLASSIFICATION
# ══════════════════════════════════════════════════════════════════

def classify_roles(clips: list[dict]) -> list[dict]:
    """
    Assign 'background' / 'foreground' / 'accent' to each clip
    using K-means on [duration, rms, spectral_centroid, zcr].

    clips: list of dicts with 'features' sub-dict.
    Returns same list with 'role' key added.
    """
    n = len(clips)
    if n == 0:
        return clips

    feature_matrix = np.array([
        [c["features"]["duration"],
         c["features"]["rms"],
         c["features"]["spectral_centroid"],
         c["features"]["zcr"]]
        for c in clips
    ], dtype=float)

    n_clusters = min(3, n)
    role_names  = {3: ["accent", "foreground", "background"],
                   2: ["foreground", "background"],
                   1: ["background"]}[n_clusters]

    if n_clusters == 1:
        clips[0]["role"] = "background"
        return clips

    scaler  = StandardScaler()
    normed  = scaler.fit_transform(feature_matrix)
    km      = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    labels  = km.fit_predict(normed)

    # Sort clusters by duration (ascending): accent < foreground < background
    centers_orig = scaler.inverse_transform(km.cluster_centers_)
    dur_order    = np.argsort(centers_orig[:, 0])  # index into cluster ids
    role_map     = {int(dur_order[i]): role_names[i] for i in range(n_clusters)}

    for clip, lbl in zip(clips, labels):
        clip["role"] = role_map[int(lbl)]

    return clips


# ══════════════════════════════════════════════════════════════════
# TIMELINE GENERATION
# ══════════════════════════════════════════════════════════════════

def generate_timeline(clips: list[dict], scene_dur: float = SCENE_DUR,
                      seed: int = 42) -> list[dict]:
    """
    Schedule each clip onto the scene timeline.
    Returns list of track dicts ready for render_mix().
    """
    rng = random.Random(seed)

    by_role: dict[str, list] = {"background": [], "foreground": [], "accent": []}
    for c in clips:
        by_role.setdefault(c.get("role", "foreground"), []).append(c)

    tracks = []

    # ── Background: start at 0, loop ─────────────────────────────
    for clip in by_role["background"]:
        tracks.append(_make_track(clip, start=0.0, volume_db=-6.0,
                                  pan=rng.uniform(-0.15, 0.15),
                                  reverb=0.25, loop=True))

    # ── Foreground: spread evenly across 70 % of scene ───────────
    fg = by_role["foreground"]
    for i, clip in enumerate(fg):
        frac  = i / max(len(fg), 1)
        start = frac * scene_dur * 0.7 + rng.uniform(-0.5, 0.5)
        start = _clamp(start, 0.0, scene_dur - clip["features"]["duration"])
        tracks.append(_make_track(clip, start=round(start, 2), volume_db=0.0,
                                  pan=rng.uniform(-0.5, 0.5),
                                  reverb=0.2, loop=False))

    # ── Accent: sparse, random placement ─────────────────────────
    for clip in by_role["accent"]:
        start = rng.uniform(scene_dur * 0.1, scene_dur * 0.85)
        start = _clamp(start, 0.0, scene_dur - clip["features"]["duration"])
        tracks.append(_make_track(clip, start=round(start, 2), volume_db=3.0,
                                  pan=rng.uniform(-0.8, 0.8),
                                  reverb=0.45, loop=False))

    return sorted(tracks, key=lambda t: t["start_time"])


def _make_track(clip: dict, start: float, volume_db: float,
                pan: float, reverb: float, loop: bool) -> dict:
    return {
        "id":           str(uuid.uuid4())[:8],
        "name":         clip["entry"].get("display_name", "?"),
        "path":         get_effective_path(clip["entry"]),
        "role":         clip.get("role", "foreground"),
        "start_time":   start,
        "duration":     clip["features"]["duration"],
        "volume_db":    volume_db,
        "pan":          round(pan, 3),
        "reverb":       round(reverb, 3),
        "loop":         loop,
        "score":        clip.get("score", 0.0),
        "matched_kw":   clip.get("matched_kw", ""),
    }


def _clamp(v, lo, hi):
    return max(lo, min(v, hi))


# ══════════════════════════════════════════════════════════════════
# SPATIAL FX
# ══════════════════════════════════════════════════════════════════

def _db_to_lin(db: float) -> float:
    return 10 ** (db / 20.0)


def _apply_pan(mono: np.ndarray, pan: float) -> np.ndarray:
    """Equal-power pan. Returns (2, N) stereo array."""
    pan    = np.clip(pan, -1.0, 1.0)
    angle  = (pan + 1.0) * np.pi / 4.0
    left   = mono * np.cos(angle)
    right  = mono * np.sin(angle)
    return np.stack([left, right], axis=0)


def _apply_reverb(mono: np.ndarray, sr: int, amount: float) -> np.ndarray:
    """Convolution reverb using a synthetic exponential IR."""
    if amount < 0.03:
        return mono
    ir_len  = int(sr * min(amount * 1.5, 1.5))   # up to 1.5 s IR
    t       = np.linspace(0, 1, ir_len)
    decay   = np.exp(-5 * t / max(amount, 0.01))
    noise   = np.random.RandomState(0).randn(ir_len) * decay
    noise  /= np.max(np.abs(noise) + 1e-9)
    reverb  = np.convolve(mono, noise * amount)[:len(mono)]
    wet     = min(0.75, amount)
    return mono * (1 - wet) + reverb * wet


def _lowpass(mono: np.ndarray, sr: int, cutoff: float) -> np.ndarray:
    """Simple butterworth LP for distance simulation."""
    nyq    = sr / 2.0
    cutoff = min(cutoff / nyq, 0.97)
    b, a   = butter(4, cutoff, btype="low")
    return lfilter(b, a, mono)


# ══════════════════════════════════════════════════════════════════
# MIX RENDER
# ══════════════════════════════════════════════════════════════════

def render_mix(tracks: list[dict],
               scene_dur: float = SCENE_DUR) -> tuple[np.ndarray, int]:
    """
    Render all tracks to a stereo float32 mix.
    Returns (stereo_array shape (2, N), sample_rate).
    """
    sr          = TARGET_SR
    total       = int(scene_dur * sr)
    mix         = np.zeros((2, total), dtype=np.float32)

    for track in tracks:
        path = track.get("path", "")
        if not path or not os.path.exists(path):
            continue
        try:
            y, _ = librosa.load(path, sr=sr, mono=True)
        except Exception:
            continue

        # Volume
        y = y * _db_to_lin(track.get("volume_db", 0.0))

        # Reverb
        y = _apply_reverb(y, sr, track.get("reverb", 0.2))

        # Stereo pan
        stereo = _apply_pan(y, track.get("pan", 0.0))   # (2, clip_len)

        # Place on timeline
        s0      = int(_clamp(track.get("start_time", 0.0) * sr, 0, total - 1))
        loop    = track.get("loop", False)
        needed  = total - s0

        if loop and stereo.shape[1] > 0:
            reps   = int(np.ceil(needed / stereo.shape[1]))
            tiled  = np.tile(stereo, (1, reps))[:, :needed]
            mix[:, s0:s0 + tiled.shape[1]] += tiled
        else:
            seg = min(stereo.shape[1], needed)
            if seg > 0:
                mix[:, s0:s0 + seg] += stereo[:, :seg]

    # Normalize
    peak = np.max(np.abs(mix))
    if peak > 0.9:
        mix *= 0.9 / peak

    return mix.astype(np.float32), sr


# ══════════════════════════════════════════════════════════════════
# FULL GENERATION CHAIN
# ══════════════════════════════════════════════════════════════════

def generate_soundscape(results: list[dict], pipeline_mode: str,
                        prompt: str, scene_dur: float = SCENE_DUR,
                        status_fn=None) -> dict:
    """
    End-to-end: retrieved results → full mix WAV on disk.
    Returns generation metadata dict.
    """
    os.makedirs(GENS_DIR, exist_ok=True)

    def st(msg):
        if status_fn:
            status_fn(msg)

    st("Extracting audio features…")
    clips = []
    for r in results:
        feat = extract_features(get_effective_path(r["entry"]))
        clips.append({**r, "features": feat})

    st("Classifying roles (K-means)…")
    clips = classify_roles(clips)

    st("Generating timeline…")
    tracks = generate_timeline(clips, scene_dur=scene_dur)

    st("Rendering mix…")
    mix, sr = render_mix(tracks, scene_dur=scene_dur)

    gid      = str(uuid.uuid4())
    wav_path = os.path.join(GENS_DIR, f"{gid}.wav")
    sf.write(wav_path, mix.T, sr)

    gen_meta = {
        "id":       gid,
        "prompt":   prompt,
        "pipeline": pipeline_mode,
        "created":  time.strftime("%Y-%m-%dT%H:%M:%S"),
        "duration": scene_dur,
        "wav_path": wav_path,
        "tracks":   tracks,
    }
    _save_gen_meta(gid, gen_meta)
    st("Done ✓")
    return gen_meta


def rerender(tracks: list[dict], gen_meta: dict,
             scene_dur: float = SCENE_DUR) -> dict:
    """Re-render with edited track params. Overwrites WAV in place."""
    mix, sr = render_mix(tracks, scene_dur=scene_dur)
    wav_path = gen_meta["wav_path"]
    sf.write(wav_path, mix.T, sr)
    gen_meta["tracks"] = tracks
    _save_gen_meta(gen_meta["id"], gen_meta)
    return gen_meta


# ══════════════════════════════════════════════════════════════════
# EXPORT
# ══════════════════════════════════════════════════════════════════

def wav_bytes(wav_path: str) -> bytes:
    with open(wav_path, "rb") as f:
        return f.read()


def mp3_bytes(wav_path: str) -> bytes | None:
    try:
        from pydub import AudioSegment
        import io
        seg = AudioSegment.from_wav(wav_path)
        buf = io.BytesIO()
        seg.export(buf, format="mp3", bitrate="192k")
        return buf.getvalue()
    except Exception:
        return None


# ══════════════════════════════════════════════════════════════════
# SAVED GENERATIONS
# ══════════════════════════════════════════════════════════════════

def _load_gens_meta() -> dict:
    if os.path.exists(GENS_META):
        try:
            with open(GENS_META) as f:
                return json.load(f)
        except Exception:
            pass
    return {}


def _save_gen_meta(gid: str, meta: dict):
    all_meta       = _load_gens_meta()
    all_meta[gid]  = meta
    with open(GENS_META, "w") as f:
        json.dump(all_meta, f, indent=2)


def get_all_generations() -> list[dict]:
    all_meta = _load_gens_meta()
    gens = [v for v in all_meta.values() if os.path.exists(v.get("wav_path", ""))]
    return sorted(gens, key=lambda x: x.get("created", ""), reverse=True)


def delete_generation(gid: str):
    all_meta = _load_gens_meta()
    entry    = all_meta.pop(gid, None)
    if entry:
        for p in [entry.get("wav_path")]:
            if p and os.path.exists(p):
                os.remove(p)
    with open(GENS_META, "w") as f:
        json.dump(all_meta, f, indent=2)
