"""
app.py — Soundscape Studio
Run: streamlit run app.py
"""
import os, base64, io, json, time
import streamlit as st
import numpy as np

# ── Ensure data directories exist ─────────────────────────────────────────────
for d in ["data/library", "data/generations", "data/embeddings"]:
    os.makedirs(d, exist_ok=True)

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Soundscape Studio",
    page_icon="🎧",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ── Global CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
  @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
  html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
  .main { background: #07090d; }
  .block-container { max-width: 1100px; padding: 2rem 2rem 4rem; }

  .page-title  { font-size:2rem; font-weight:700; color:#00ccee; letter-spacing:.04em; margin-bottom:.25rem; }
  .page-sub    { color:#374f62; font-size:.95rem; margin-bottom:2rem; }

  .pill { display:inline-block; padding:2px 10px; border-radius:20px; font-size:.75rem;
          font-weight:600; letter-spacing:.06em; }
  .pill-bg   { background:#0a1520; color:#00ccee; border:1px solid #00ccee44; }
  .pill-fg   { background:#0a1a10; color:#3dffaa; border:1px solid #3dffaa44; }
  .pill-acc  { background:#1a1020; color:#aa77ff; border:1px solid #aa77ff44; }

  .track-card { background:#0d1017; border:1px solid #1c2a3a; border-radius:10px;
                padding:14px 18px; margin-bottom:10px; }
  .track-name { font-weight:600; font-size:.95rem; color:#c5daea; }
  .track-meta { font-size:.8rem; color:#374f62; margin-top:2px; }

  .gen-card   { background:#0d1017; border:1px solid #1c2a3a; border-radius:10px;
                padding:16px 18px; margin-bottom:10px; }

  .stButton > button {
    border-radius: 8px !important;
    font-weight: 600 !important;
    letter-spacing: .04em !important;
  }
  div[data-testid="stAudio"] audio { width: 100%; border-radius: 8px; }
</style>
""", unsafe_allow_html=True)

# ── Session state defaults ─────────────────────────────────────────────────────
DEFAULTS = dict(
    page="home",
    prompt="",
    pipeline="fuzzy",
    generation=None,
    edit_mode=False,
    edit_tracks=None,
)
for k, v in DEFAULTS.items():
    if k not in st.session_state:
        st.session_state[k] = v


def goto(page: str):
    st.session_state.page = page
    st.rerun()


# ══════════════════════════════════════════════════════════════════════════════
# HELPERS
# ══════════════════════════════════════════════════════════════════════════════

def audio_player(wav_path: str, label: str = ""):
    """Render a full-width HTML5 audio player with scrub bar."""
    if not wav_path or not os.path.exists(wav_path):
        st.warning("Audio file not found.")
        return
    with open(wav_path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode()
    if label:
        st.caption(label)
    st.markdown(f"""
    <audio controls style="width:100%;margin:8px 0;border-radius:8px;">
      <source src="data:audio/wav;base64,{b64}" type="audio/wav">
    </audio>""", unsafe_allow_html=True)


def role_pill(role: str) -> str:
    cls = {"background": "pill-bg", "foreground": "pill-fg",
           "accent": "pill-acc"}.get(role, "pill-bg")
    return f'<span class="pill {cls}">{role.upper()}</span>'


def download_buttons(wav_path: str, stem: str = "soundscape"):
    from backend.audio_engine import wav_bytes, mp3_bytes
    col1, col2 = st.columns(2)
    with col1:
        data = wav_bytes(wav_path)
        st.download_button("⬇ Download WAV", data, f"{stem}.wav",
                           "audio/wav", use_container_width=True)
    with col2:
        mp3 = mp3_bytes(wav_path)
        if mp3:
            st.download_button("⬇ Download MP3", mp3, f"{stem}.mp3",
                               "audio/mp3", use_container_width=True)
        else:
            st.button("⬇ MP3 (needs ffmpeg)", disabled=True, use_container_width=True,
                      help="Install ffmpeg to enable MP3 export.")


def nav_bar():
    cols = st.columns([3, 1, 1, 1, 1])
    with cols[0]:
        st.markdown('<span class="page-title">🎧 Soundscape Studio</span>',
                    unsafe_allow_html=True)
    with cols[1]:
        if st.button("🏠 Home", use_container_width=True):
            goto("home")
    with cols[2]:
        if st.button("📁 Library", use_container_width=True):
            goto("library")
    with cols[3]:
        if st.button("💾 Saved", use_container_width=True):
            goto("saved")
    with cols[4]:
        from backend.library import get_all_files
        n = len(get_all_files())
        st.metric("Library", f"{n} files")
    st.divider()


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 1 — HOME
# ══════════════════════════════════════════════════════════════════════════════

def page_home():
    nav_bar()
    st.markdown('<div class="page-title">Create a Soundscape</div>', unsafe_allow_html=True)
    st.markdown('<div class="page-sub">Describe the sound environment you want to generate.</div>',
                unsafe_allow_html=True)

    from backend.library import get_all_files
    from backend.pipelines import pipeline_available

    # ── Prompt box ────────────────────────────────────────────────
    prompt = st.text_area(
        "Scene description",
        value=st.session_state.prompt,
        height=120,
        placeholder="e.g. Heavy rain with distant thunder in a quiet forest at night",
        help="Describe the soundscape. The more descriptive, the better the result.",
    )
    st.session_state.prompt = prompt

    # ── Pipeline selector ─────────────────────────────────────────
    st.markdown("#### Retrieval Pipeline")
    col1, col2, col3 = st.columns(3)

    PIPELINE_INFO = {
        "fuzzy": {
            "label": "🔤 Rudimentary — Fuzzy Matching",
            "desc":  "Matches your words against file names and tags using text similarity. "
                     "Fast, no ML model, works offline. Best for simple, literal descriptions.",
        },
        "sentence": {
            "label": "🧠 Intermediate — Semantic Retrieval",
            "desc":  "Uses SentenceTransformer (all-MiniLM-L6-v2) to understand the meaning "
                     "of your description and retrieve semantically similar sounds.",
        },
        "clap": {
            "label": "🚀 Advanced — CLAP Cross-Modal",
            "desc":  "Encodes both your text and the audio directly into a shared semantic "
                     "space using CLAP. Most accurate. Requires CLAP installed and ~1 GB download.",
        },
    }

    for col, (mode, info) in zip([col1, col2, col3], PIPELINE_INFO.items()):
        with col:
            ok, reason = pipeline_available(mode)
            selected   = st.session_state.pipeline == mode
            border     = "2px solid #00ccee" if selected else "1px solid #1c2a3a"
            if st.button(
                info["label"] + ("  ✓" if selected else ""),
                key=f"sel_{mode}",
                use_container_width=True,
                disabled=not ok,
                help=reason if not ok else info["desc"],
            ):
                st.session_state.pipeline = mode
                st.rerun()
            st.caption(info["desc"])
            if not ok:
                st.caption(f"⚠ {reason}")

    st.markdown("---")

    # ── Generate button ───────────────────────────────────────────
    files = get_all_files()
    if not files:
        st.warning("Your library is empty. Upload audio files first →")
    if not prompt.strip():
        st.info("Enter a scene description above to get started.")

    col_gen, col_lib = st.columns([2, 1])
    with col_gen:
        if st.button("🎼  Generate Soundscape", type="primary",
                     disabled=not prompt.strip() or not files,
                     use_container_width=True):
            st.session_state.generation = None
            st.session_state.edit_mode  = False
            goto("generate")

    with col_lib:
        if st.button("📁  Open Library", use_container_width=True):
            goto("library")

    if st.button("💾  Saved Generations", use_container_width=True):
        goto("saved")


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 2A — GENERATE / PLAYBACK / EDITOR
# ══════════════════════════════════════════════════════════════════════════════

def page_generate():
    nav_bar()
    from backend.pipelines import run_pipeline
    from backend.audio_engine import (generate_soundscape, rerender,
                                       wav_bytes, mp3_bytes, render_mix)
    import soundfile as sf

    prompt   = st.session_state.prompt
    pipeline = st.session_state.pipeline

    # ── Top bar ───────────────────────────────────────────────────
    c1, c2 = st.columns([5, 1])
    with c1:
        st.markdown(f'<div class="page-title">🎧 Generated Soundscape</div>',
                    unsafe_allow_html=True)
        st.markdown(f'<div class="page-sub">Pipeline: <b>{pipeline.upper()}</b> · '
                    f'Prompt: <i>"{prompt}"</i></div>', unsafe_allow_html=True)
    with c2:
        if st.button("← Back to Home", use_container_width=True):
            goto("home")

    # ── Run pipeline + generation if not done yet ─────────────────
    if st.session_state.generation is None:
        status = st.empty()
        progress = st.progress(0)

        def upd(msg):
            status.info(msg)

        upd("Searching library…")
        results = run_pipeline(prompt, pipeline, status_fn=upd)
        progress.progress(25)

        if not results:
            st.error("No matching sounds found in your library. "
                     "Try a different description or upload more files.")
            return

        upd(f"Found {len(results)} matches — generating soundscape…")
        progress.progress(50)

        gen = generate_soundscape(
            results, pipeline, prompt,
            scene_dur=30.0,
            status_fn=upd,
        )
        progress.progress(100)
        time.sleep(0.3)
        status.empty()
        progress.empty()

        st.session_state.generation  = gen
        st.session_state.edit_tracks = [dict(t) for t in gen["tracks"]]

    gen    = st.session_state.generation
    tracks = st.session_state.edit_tracks or gen["tracks"]

    # ── Audio player ──────────────────────────────────────────────
    st.subheader("▶ Playback")
    audio_player(gen["wav_path"], label=f"Scene · {gen['duration']:.0f}s")

    # ── Download ──────────────────────────────────────────────────
    download_buttons(gen["wav_path"], stem=f"soundscape_{gen['id'][:8]}")

    st.markdown("---")

    # ── Edit prompt & regenerate ──────────────────────────────────
    st.subheader("✏ Edit Prompt & Regenerate")
    new_prompt = st.text_area("Prompt", value=prompt, height=80, key="regen_prompt")
    new_pipe   = st.selectbox("Pipeline",
                              options=["fuzzy", "sentence", "clap"],
                              index=["fuzzy", "sentence", "clap"].index(pipeline),
                              format_func=lambda x: {"fuzzy":"Rudimentary (Fuzzy)",
                                                     "sentence":"Intermediate (Semantic)",
                                                     "clap":"Advanced (CLAP)"}[x])
    if st.button("⟳  Regenerate", type="primary"):
        st.session_state.prompt     = new_prompt
        st.session_state.pipeline   = new_pipe
        st.session_state.generation = None
        st.session_state.edit_mode  = False
        st.rerun()

    st.markdown("---")

    # ── Track editor ──────────────────────────────────────────────
    edit_open = st.toggle("🎛 Show Track Editor", value=st.session_state.edit_mode)
    st.session_state.edit_mode = edit_open

    if edit_open:
        st.subheader("🎛 Track Editor")
        st.caption("Adjust each track, then click Re-render to hear the changes.")

        edited_tracks = []
        for i, t in enumerate(tracks):
            with st.container():
                st.markdown(
                    f'<div class="track-card">'
                    f'<div class="track-name">{t["name"]} {role_pill(t["role"])}</div>'
                    f'<div class="track-meta">Matched: <b>{t["matched_kw"]}</b> · '
                    f'Score: {t["score"]:.2f} · {t["duration"]:.1f}s · '
                    f'{"LOOP" if t["loop"] else "one-shot"}</div>'
                    f'</div>',
                    unsafe_allow_html=True,
                )
                c1, c2, c3, c4 = st.columns(4)
                with c1:
                    start = st.slider(f"Start (s)##{i}", 0.0, 29.0,
                                      float(t["start_time"]), 0.5, key=f"start_{i}")
                with c2:
                    vol = st.slider(f"Volume (dB)##{i}", -24.0, 6.0,
                                    float(t["volume_db"]), 0.5, key=f"vol_{i}")
                with c3:
                    pan = st.slider(f"Pan L ↔ R##{i}", -1.0, 1.0,
                                    float(t["pan"]), 0.05, key=f"pan_{i}")
                with c4:
                    reverb = st.slider(f"Reverb##{i}", 0.0, 1.0,
                                       float(t["reverb"]), 0.05, key=f"rev_{i}")

                edited_tracks.append({**t,
                                       "start_time": start,
                                       "volume_db":  vol,
                                       "pan":        pan,
                                       "reverb":     reverb})

        st.session_state.edit_tracks = edited_tracks

        if st.button("🔄 Re-render with Edits", type="primary"):
            with st.spinner("Re-rendering…"):
                gen = rerender(edited_tracks, gen, scene_dur=gen["duration"])
                st.session_state.generation = gen
            st.success("Re-rendered!")
            st.rerun()


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 2B — LIBRARY
# ══════════════════════════════════════════════════════════════════════════════

def page_library():
    nav_bar()
    from backend.library import (get_all_files, add_file, delete_file,
                                  update_file, get_effective_path)

    st.markdown('<div class="page-title">📁 Sound Library</div>', unsafe_allow_html=True)
    st.markdown('<div class="page-sub">Upload and manage your audio samples.</div>',
                unsafe_allow_html=True)

    # ── Upload ────────────────────────────────────────────────────
    with st.expander("➕ Upload New Files", expanded=True):
        uploaded = st.file_uploader(
            "Choose audio files",
            type=["wav", "mp3", "flac", "ogg", "aiff", "m4a"],
            accept_multiple_files=True,
        )
        if uploaded:
            col_name, col_tags = st.columns(2)
            with col_name:
                batch_name = st.text_input("Display name (leave blank = use filename)")
            with col_tags:
                batch_tags = st.text_input("Tags (comma-separated, e.g. rain, ambient, water)")

            if st.button("💾 Add to Library", type="primary"):
                tags_list = [t.strip() for t in batch_tags.split(",") if t.strip()]
                for uf in uploaded:
                    with st.spinner(f"Adding {uf.name}…"):
                        add_file(uf, display_name=batch_name or "", tags=tags_list)
                st.success(f"Added {len(uploaded)} file(s).")
                st.rerun()

    # ── File list ─────────────────────────────────────────────────
    files = get_all_files()
    if not files:
        st.info("No files yet. Upload audio above to get started.")
        return

    st.markdown(f"**{len(files)} files in library**")

    audio_ref = st.empty()  # shared single audio player

    for f in files:
        with st.expander(f"🎵  {f['display_name']}  ·  {f.get('duration',0):.1f}s", expanded=False):
            c1, c2 = st.columns([3, 1])

            with c1:
                path = get_effective_path(f)
                audio_player(path)

            with c2:
                tags_str = ", ".join(f.get("tags", []))
                st.caption(f"Original: `{f['original_name']}`")
                st.caption(f"Added: {f['added'][:10]}")

            # Edit form
            with st.form(key=f"edit_{f['id']}"):
                new_name = st.text_input("Display name", value=f["display_name"])
                new_tags = st.text_input("Tags (comma-separated)",
                                          value=", ".join(f.get("tags", [])))
                dur      = f.get("duration", 10.0)
                col_cs, col_ce = st.columns(2)
                with col_cs:
                    crop_s = st.number_input("Crop start (s)", 0.0, dur,
                                              value=float(f.get("crop_start", 0.0)),
                                              step=0.1)
                with col_ce:
                    crop_e = st.number_input("Crop end (s)", 0.01, dur,
                                              value=float(f.get("crop_end", dur)),
                                              step=0.1)

                col_save, col_del = st.columns(2)
                with col_save:
                    if st.form_submit_button("💾 Save Changes", type="primary",
                                             use_container_width=True):
                        tags_list = [t.strip() for t in new_tags.split(",") if t.strip()]
                        update_file(f["id"],
                                    display_name=new_name,
                                    tags=tags_list,
                                    crop_start=crop_s,
                                    crop_end=crop_e)
                        st.success("Saved.")
                        st.rerun()
                with col_del:
                    if st.form_submit_button("🗑 Delete", use_container_width=True):
                        delete_file(f["id"])
                        st.warning("Deleted.")
                        st.rerun()


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 2C — SAVED GENERATIONS
# ══════════════════════════════════════════════════════════════════════════════

def page_saved():
    nav_bar()
    from backend.audio_engine import (get_all_generations, delete_generation,
                                       wav_bytes, mp3_bytes)

    st.markdown('<div class="page-title">💾 Saved Generations</div>', unsafe_allow_html=True)
    st.markdown('<div class="page-sub">All your previously generated soundscapes.</div>',
                unsafe_allow_html=True)

    gens = get_all_generations()
    if not gens:
        st.info("No saved generations yet. Create one from the Home page.")
        if st.button("← Back to Home"):
            goto("home")
        return

    st.markdown(f"**{len(gens)} saved soundscapes**")

    for g in gens:
        with st.expander(
            f"🎧  \"{g['prompt'][:60]}{'…' if len(g['prompt'])>60 else ''}\"  "
            f"·  {g['duration']:.0f}s  ·  {g['created'][:16].replace('T',' ')}",
            expanded=False,
        ):
            st.markdown(
                f"**Pipeline:** {g['pipeline'].upper()}  ·  "
                f"**ID:** `{g['id'][:8]}`  ·  "
                f"**Tracks:** {len(g.get('tracks',[]))}",
                unsafe_allow_html=False,
            )

            audio_player(g["wav_path"])
            download_buttons(g["wav_path"], stem=f"soundscape_{g['id'][:8]}")

            # Track list
            tracks = g.get("tracks", [])
            if tracks:
                st.markdown("**Tracks in this generation:**")
                for t in tracks:
                    st.markdown(
                        f"- {t['name']} {role_pill(t['role'])}  "
                        f"start {t['start_time']:.1f}s  "
                        f"vol {t['volume_db']:+.0f}dB  "
                        f"pan {t['pan']:+.2f}  "
                        f"reverb {t['reverb']:.2f}",
                        unsafe_allow_html=True,
                    )

            if st.button(f"🗑 Delete this generation", key=f"del_{g['id']}"):
                delete_generation(g["id"])
                st.warning("Deleted.")
                st.rerun()


# ══════════════════════════════════════════════════════════════════════════════
# ROUTER
# ══════════════════════════════════════════════════════════════════════════════

PAGE_MAP = {
    "home":     page_home,
    "generate": page_generate,
    "library":  page_library,
    "saved":    page_saved,
}

PAGE_MAP.get(st.session_state.page, page_home)()
