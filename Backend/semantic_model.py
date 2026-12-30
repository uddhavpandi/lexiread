"""Local semantic model: sentence embeddings for meaning-preserving correction.

Uses a quantized ONNX copy of `sentence-transformers/all-MiniLM-L6-v2`
(bundled in resources/models/language/). No network access or API key is
needed at runtime.

It is used to
  * guard grammar/model rewrites so they keep the original meaning
    (`is_meaning_preserved`),
  * score coherence between sentences of a page (`document_coherence`),
  * report a semantic-preservation score in the correction response.
"""
from __future__ import annotations

import math
import os
from functools import lru_cache
from pathlib import Path

import numpy as np

_MODEL_DIR = Path(
    os.getenv(
        "LEXI_LANGUAGE_MODEL_DIR",
        Path(__file__).resolve().parent.parent / "resources" / "models" / "language",
    )
)
_EMBED_MODEL = _MODEL_DIR / "embed-model.onnx"
_EMBED_TOKENIZER = _MODEL_DIR / "embed-tokenizer.json"


def available() -> bool:
    return _EMBED_MODEL.is_file() and _EMBED_TOKENIZER.is_file()


@lru_cache(maxsize=1)
def _load():
    if not available():
        return None, None
    try:
        import onnxruntime as ort
        from tokenizers import Tokenizer

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = int(os.getenv("LEXI_ORT_THREADS", "4"))
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        session = ort.InferenceSession(
            str(_EMBED_MODEL), sess_options=opts, providers=["CPUExecutionProvider"]
        )
        tokenizer = Tokenizer.from_file(str(_EMBED_TOKENIZER))
        tokenizer.enable_truncation(max_length=256)
        return session, tokenizer
    except Exception:
        return None, None


@lru_cache(maxsize=512)
def _embed_cached(text: str) -> tuple[float, ...] | None:
    session, tokenizer = _load()
    if session is None or tokenizer is None:
        return None
    text = (text or "").strip()
    if not text:
        return None
    try:
        enc = tokenizer.encode(text)
        ids = np.array([enc.ids], dtype=np.int64)
        mask = np.array([enc.attention_mask], dtype=np.int64)
        feeds = {"input_ids": ids, "attention_mask": mask}
        names = {i.name for i in session.get_inputs()}
        if "token_type_ids" in names:
            feeds["token_type_ids"] = np.zeros_like(ids)
        out = session.run(None, feeds)[0]
        if out.ndim == 3:
            vec = out[0]
            m = mask[0][:, None].astype(np.float32)
            pooled = (vec * m).sum(axis=0) / np.clip(m.sum(), 1e-6, None)
        else:
            pooled = out[0]
        norm = float(np.linalg.norm(pooled))
        if norm <= 1e-8 or not math.isfinite(norm):
            return None
        pooled = pooled / norm
        return tuple(float(x) for x in pooled)
    except Exception:
        return None


def embed(text: str):
    """Return a normalized 384-d embedding or None if the model is unavailable."""
    vec = _embed_cached(text)
    return np.array(vec, dtype=np.float32) if vec is not None else None


def similarity(a: str, b: str) -> float | None:
    """Cosine similarity of two texts in [-1, 1], or None if unavailable."""
    va, vb = _embed_cached(a), _embed_cached(b)
    if va is None or vb is None:
        return None
    return float(sum(x * y for x, y in zip(va, vb)))


def is_meaning_preserved(original: str, candidate: str, threshold: float = 0.62) -> bool:
    """True when `candidate` keeps the meaning of `original` closely enough.

    If the embedding model is unavailable this returns True (fall back to the
    deterministic structural guards in the caller).
    """
    score = similarity(original, candidate)
    if score is None:
        return True
    return score >= threshold


def document_coherence(sentences: list[str]) -> float | None:
    """Average cosine similarity between each sentence and the page centroid."""
    vectors = [embed(s) for s in sentences if s and s.strip()]
    vectors = [v for v in vectors if v is not None]
    if len(vectors) < 2:
        return None
    stack = np.stack(vectors)
    centroid = stack.mean(axis=0)
    norm = float(np.linalg.norm(centroid))
    if norm <= 1e-8:
        return None
    centroid /= norm
    sims = stack @ centroid
    return float(np.mean(sims))


def semantic_preservation_score(original: str, corrected: str) -> float | None:
    """Similarity between the full original and corrected text."""
    if not original.strip() or not corrected.strip():
        return None
    return similarity(original, corrected)
