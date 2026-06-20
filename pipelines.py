"""
backend/pipelines.py
Three retrieval pipelines returning a ranked list of library files.

All pipelines return:
    [{"entry": <library dict>, "score": float, "matched_kw": str}, ...]

Pipeline 1 — Rudimentary  : rapidfuzz token-set ratio on name + tags
Pipeline 2 — Intermediate : SentenceTransformer cosine similarity
Pipeline 3 — Advanced     : CLAP cross-modal text↔audio embedding
"""

from __future__ import annotations
import os, re
import numpy as np
from backend.library import get_all_files, get_effective_path, get_searchable_text

# ── Optional imports (graceful degradation) ────────────────────────────────────
try:
    from rapidfuzz import process as fz_process, fuzz
    FUZZY_OK = True
except ImportError:
    FUZZY_OK = False

try:
    from sentence_transformers import SentenceTransformer, util as st_util
    ST_OK = True
except ImportError:
    ST_OK = False

try:
    import spacy
    _nlp = spacy.load("en_core_web_sm")
    SPACY_OK = True
except Exception:
    _nlp  = None
    SPACY_OK = False

try:
    from msclap import CLAP as MsCLAP
    CLAP_BACKEND = "msclap"
except ImportError:
    try:
        import laion_clap
        CLAP_BACKEND = "laion"
    except ImportError:
        CLAP_BACKEND = None

CLAP_OK = CLAP_BACKEND is not None

TOP_N = 8  # max results per pipeline


# ── Keyword extraction ─────────────────────────────────────────────────────────

def extract_keywords(text: str) -> list[str]:
    """Extract meaningful tokens via spaCy (NOUN/VERB/ADJ) or simple split."""
    text = text.strip()
    if not text:
        return []
    if SPACY_OK and _nlp:
        doc = _nlp(text)
        kws = [
            t.lemma_.lower()
            for t in doc
            if t.pos_ in ("NOUN", "VERB", "ADJ", "PROPN")
            and not t.is_stop
            and len(t.lemma_) > 2
        ]
        return list(dict.fromkeys(kws)) or [text.lower()]
    # Fallback
    stop = {"the","a","an","with","and","of","in","on","at","is","are",
            "some","very","quite","to","for","by","be","as","or","it"}
    return [w.lower() for w in re.split(r"\W+", text) if w.lower() not in stop and len(w) > 2]


# ── Pipeline 1: Rudimentary (fuzzy text) ──────────────────────────────────────

def fuzzy_pipeline(prompt: str) -> list[dict]:
    """
    Match prompt keywords against library file names + tags using
    token-set-ratio fuzzy matching. No ML model required.
    """
    files = get_all_files()
    if not files:
        return []
    if not FUZZY_OK:
        # Bare fallback: substring search
        kws = extract_keywords(prompt)
        results = []
        for entry in files:
            blob = get_searchable_text(entry)
            score = max((80 if kw in blob else 0) for kw in kws) if kws else 0
            if score > 0:
                results.append({"entry": entry, "score": score / 100, "matched_kw": prompt})
        return sorted(results, key=lambda x: -x["score"])[:TOP_N]

    kws = extract_keywords(prompt)
    if not kws:
        kws = [prompt.strip().lower()]

    scored: dict[str, dict] = {}
    choices = {e["id"]: get_searchable_text(e) for e in files}

    for kw in kws:
        hits = fz_process.extract(
            kw,
            choices,
            scorer=fuzz.token_set_ratio,
            limit=TOP_N,
            score_cutoff=40,
        )
        for fid, raw_score, _ in hits:
            norm = raw_score / 100.0
            if fid not in scored or scored[fid]["score"] < norm:
                entry = next(e for e in files if e["id"] == fid)
                scored[fid] = {"entry": entry, "score": norm, "matched_kw": kw}

    return sorted(scored.values(), key=lambda x: -x["score"])[:TOP_N]


# ── Pipeline 2: Intermediate (SentenceTransformer) ────────────────────────────

_st_model: SentenceTransformer | None = None


def _load_st_model() -> SentenceTransformer | None:
    global _st_model
    if _st_model is None and ST_OK:
        _st_model = SentenceTransformer("all-MiniLM-L6-v2")
    return _st_model


def sentence_pipeline(prompt: str) -> list[dict]:
    """
    Encode the prompt and all library descriptions with SentenceTransformer,
    then rank by cosine similarity.
    """
    files = get_all_files()
    if not files:
        return []

    model = _load_st_model()
    if model is None:
        return fuzzy_pipeline(prompt)  # graceful fallback

    kws = extract_keywords(prompt)
    query_texts = kws if kws else [prompt]

    # Encode corpus
    corpus = [get_searchable_text(e) for e in files]
    corpus_embs = model.encode(corpus, convert_to_tensor=True, show_progress_bar=False)

    scored: dict[str, dict] = {}
    for kw in query_texts:
        qemb = model.encode(kw, convert_to_tensor=True, show_progress_bar=False)
        sims = st_util.cos_sim(qemb, corpus_embs)[0].cpu().numpy()
        for i, score in enumerate(sims):
            fid = files[i]["id"]
            if fid not in scored or scored[fid]["score"] < float(score):
                scored[fid] = {"entry": files[i], "score": float(score), "matched_kw": kw}

    return sorted(scored.values(), key=lambda x: -x["score"])[:TOP_N]


# ── Pipeline 3: Advanced (CLAP) ───────────────────────────────────────────────

_clap_model = None


def _load_clap():
    global _clap_model
    if _clap_model is not None:
        return _clap_model
    if CLAP_BACKEND == "msclap":
        _clap_model = MsCLAP(version="2023", use_cuda=False)
    elif CLAP_BACKEND == "laion":
        import laion_clap
        m = laion_clap.CLAP_Module(enable_fusion=False, amodel="HTSAT-base")
        m.load_ckpt()
        _clap_model = m
    return _clap_model


def _clap_text_embed(model, texts: list[str]) -> np.ndarray:
    if CLAP_BACKEND == "msclap":
        return model.get_text_embeddings(texts)
    else:
        return model.get_text_embedding(texts, use_tensor=False)


def _clap_audio_embed(model, paths: list[str]) -> np.ndarray:
    if CLAP_BACKEND == "msclap":
        return model.get_audio_embeddings(paths, resample=True)
    else:
        return model.get_audio_embedding_from_filelist(paths, use_tensor=False)


def clap_pipeline(prompt: str, status_fn=None) -> list[dict]:
    """
    Advanced CLAP pipeline:
    Text → CLAP embedding ←→ Audio → CLAP embedding → cosine similarity.
    status_fn: optional callable(msg) for progress reporting.
    """
    files = get_all_files()
    if not files:
        return []
    if not CLAP_OK:
        if status_fn:
            status_fn("CLAP not installed — falling back to SentenceTransformer.")
        return sentence_pipeline(prompt)

    if status_fn:
        status_fn("Loading CLAP model (first run downloads ~1 GB)…")
    model = _load_clap()
    if model is None:
        return sentence_pipeline(prompt)

    kws = extract_keywords(prompt)
    query_texts = kws if kws else [prompt]

    # Audio embeddings
    audio_paths = [get_effective_path(e) for e in files]
    valid_pairs = [(e, p) for e, p in zip(files, audio_paths) if os.path.exists(p)]
    if not valid_pairs:
        return []
    v_files, v_paths = zip(*valid_pairs)

    if status_fn:
        status_fn(f"Embedding {len(v_paths)} audio files…")
    audio_embs = _clap_audio_embed(model, list(v_paths))  # (N, D)
    audio_embs = audio_embs / (np.linalg.norm(audio_embs, axis=1, keepdims=True) + 1e-8)

    if status_fn:
        status_fn("Matching text to audio…")
    text_embs = _clap_text_embed(model, query_texts)  # (K, D)
    text_embs = text_embs / (np.linalg.norm(text_embs, axis=1, keepdims=True) + 1e-8)

    # Cosine similarity: (K, N) → take max over keywords
    sims = text_embs @ audio_embs.T  # (K, N)
    best_sim = sims.max(axis=0)       # (N,)
    best_kw  = [query_texts[int(sims[:, i].argmax())] for i in range(len(v_files))]

    results = [
        {"entry": e, "score": float(best_sim[i]), "matched_kw": best_kw[i]}
        for i, e in enumerate(v_files)
    ]
    return sorted(results, key=lambda x: -x["score"])[:TOP_N]


# ── Dispatcher ─────────────────────────────────────────────────────────────────

def run_pipeline(prompt: str, mode: str, status_fn=None) -> list[dict]:
    """
    mode: 'fuzzy' | 'sentence' | 'clap'
    Returns list of result dicts.
    """
    if mode == "fuzzy":
        return fuzzy_pipeline(prompt)
    elif mode == "sentence":
        return sentence_pipeline(prompt)
    elif mode == "clap":
        return clap_pipeline(prompt, status_fn=status_fn)
    return []


def pipeline_available(mode: str) -> tuple[bool, str]:
    """Returns (available, reason_if_not)."""
    if mode == "fuzzy":
        if not FUZZY_OK:
            return False, "rapidfuzz not installed — run: pip install rapidfuzz"
        return True, ""
    if mode == "sentence":
        if not ST_OK:
            return False, "sentence-transformers not installed — run: pip install sentence-transformers"
        return True, ""
    if mode == "clap":
        if not CLAP_OK:
            return False, "CLAP not installed — uncomment msclap or laion-clap in requirements.txt and reinstall."
        return True, ""
    return False, "Unknown mode"
