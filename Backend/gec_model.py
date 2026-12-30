"""Local neural grammar-error-correction model (ONNX, offline).

Bundled model: `visheratin/t5-efficient-mini-grammar-correction` exported to
ONNX int8 (encoder ~19 MB, decoder ~34 MB) in resources/models/language/.
Greedy decoding on CPU takes ~10 ms per sentence, so it is practical to run on
every line of a handwritten page.

The neural model is used as a *proposer*: its rewrite is only applied after a
conservative diff filter (see `grammar_model._accept_model_edits`), so it
cannot introduce content words, change meaning, or rewrite fragments. The
deterministic grammar rules run first and handle the common cases; this model
adds generalisation for subject-verb agreement with arbitrary noun phrases,
articles, prepositions and learner spelling patterns.
"""
from __future__ import annotations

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
_ENCODER = Path(os.getenv("LEXI_GEC_ENCODER", _MODEL_DIR / "gec-encoder.onnx"))
_DECODER = Path(os.getenv("LEXI_GEC_DECODER", _MODEL_DIR / "gec-decoder.onnx"))
_TOKENIZER = Path(os.getenv("LEXI_GEC_TOKENIZER", _MODEL_DIR / "gec-tokenizer.json"))


def enabled() -> bool:
    flag = os.getenv("LEXI_GRAMMAR_MODEL", "auto").strip().lower()
    if flag in {"0", "false", "no", "off", "never"}:
        return False
    return available()


def available() -> bool:
    return _ENCODER.is_file() and _DECODER.is_file() and _TOKENIZER.is_file()


@lru_cache(maxsize=1)
def _load():
    if not available():
        return None
    try:
        import onnxruntime as ort
        from tokenizers import Tokenizer

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = int(os.getenv("LEXI_ORT_THREADS", "4"))
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        encoder = ort.InferenceSession(
            str(_ENCODER), sess_options=opts, providers=["CPUExecutionProvider"]
        )
        decoder = ort.InferenceSession(
            str(_DECODER), sess_options=opts, providers=["CPUExecutionProvider"]
        )
        tokenizer = Tokenizer.from_file(str(_TOKENIZER))
        return encoder, decoder, tokenizer
    except Exception:
        return None


def propose_correction(sentence: str, max_new_tokens: int = 80) -> str | None:
    """Return the model's corrected sentence, or None if unavailable/failed."""
    loaded = _load()
    if loaded is None:
        return None
    encoder, decoder, tokenizer = loaded
    sentence = (sentence or "").strip()
    if not sentence:
        return None
    try:
        enc = tokenizer.encode(sentence)
        ids = enc.ids[:256]
        if not ids:
            return None
        inp = np.array([ids], dtype=np.int64)
        mask = np.ones_like(inp)
        hidden = encoder.run(
            None, {"input_ids": inp, "attention_mask": mask}
        )[0]
        out_ids = [0]  # T5 decoder_start_token_id (pad)
        for _ in range(max_new_tokens):
            dec = np.array([out_ids], dtype=np.int64)
            logits = decoder.run(
                None,
                {
                    "input_ids": dec,
                    "encoder_attention_mask": mask,
                    "encoder_hidden_states": hidden,
                },
            )[0]
            nxt = int(np.argmax(logits[0, -1]))
            if nxt == 1:  # </s>
                break
            out_ids.append(nxt)
        text = tokenizer.decode(out_ids, skip_special_tokens=True).strip()
        return text or None
    except Exception:
        return None
