"""End-to-end local language checker: spelling -> grammar/syntax -> semantic.

Pipeline (all offline, no API keys):
  1. correction_model.correct_text  — spelling, common misspellings, missing
     apostrophes, letter reversals.
  2. grammar_model.correct_grammar  — deterministic grammar/syntax rules plus
     the local T5 grammar model (accepted only through a conservative diff
     filter).
  3. semantic_model                 — sentence-embedding similarity guard and
     meaning-preservation score.
"""
from __future__ import annotations

import re
from pathlib import Path

import correction_model as cm
import grammar_model as gm

try:
    import semantic_model
except Exception:  # pragma: no cover
    semantic_model = None

try:
    import gec_model
except Exception:  # pragma: no cover
    gec_model = None


def _dedupe_mistakes(mistakes: list[dict]) -> list[dict]:
    out, seen = [], set()
    for m in mistakes:
        found = str(m.get("found", "")).strip()
        corrected = str(m.get("corrected", "")).strip()
        explanation = str(m.get("explanation", "")).strip()
        if not found or found == corrected:
            continue
        key = (found.lower(), corrected.lower(), explanation.lower())
        if key in seen:
            continue
        seen.add(key)
        out.append({
            "found": found,
            "corrected": corrected,
            "explanation": explanation,
            "type": str(m.get("type", "spelling")),
            "category": str(m.get("category", "")),
        })
    return out


def check_text(text: str, use_model: bool | None = None,
               use_semantic_guard: bool = True) -> dict:
    """Correct spelling + grammar and return text, mistakes and metadata."""
    original = text or ""

    # 1) spelling / misspellings / missing apostrophes
    spelled, spelling_mistakes = cm.correct_text(original)

    # 2) grammar rules + neural grammar model
    corrected, grammar_mistakes, grammar_meta = gm.correct_grammar(
        spelled, use_model=use_model, use_semantic_guard=use_semantic_guard
    )

    mistakes = _dedupe_mistakes(spelling_mistakes + grammar_mistakes)

    # 3) semantic model: preservation score + page coherence
    semantic_meta: dict = {"available": False}
    if semantic_model is not None and semantic_model.available():
        semantic_meta["available"] = True
        try:
            score = semantic_model.semantic_preservation_score(original, corrected)
            sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", corrected) if s.strip()]
            coherence = semantic_model.document_coherence(sentences)
            semantic_meta["preservation"] = round(score, 3) if score is not None else None
            semantic_meta["coherence"] = round(coherence, 3) if coherence is not None else None
        except Exception:
            pass

    by_type: dict[str, int] = {}
    for m in mistakes:
        t = m.get("type", "spelling")
        by_type[t] = by_type.get(t, 0) + 1

    return {
        "original_text": original,
        "corrected_text": corrected,
        "mistakes": mistakes,
        "meta": {
            "spelling": by_type.get("spelling", 0),
            "grammar": by_type.get("grammar", 0),
            "punctuation": by_type.get("punctuation", 0),
            "total": len(mistakes),
            "grammar_meta": grammar_meta,
            "grammar_model": bool(
                grammar_meta.get("model", {}).get("enabled", False)
            ),
            "semantic": semantic_meta,
        },
    }
