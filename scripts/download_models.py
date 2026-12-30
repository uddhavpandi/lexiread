#!/usr/bin/env python3
"""One-time setup: download the bundled local language/OCR models and data.

Runtime never downloads anything: this script only populates:
  * resources/models/handwriting  — ONNX handwriting OCR models
  * resources/models/language     — ONNX neural grammar (GEC) + semantic
                                    sentence-embedding models
  * resources/dictionaries        — frequency-ordered English word list
                                    (~47k words) and a large standard English
                                    guard dictionary (~360k words)

so the app can load everything from disk fully offline. Re-running skips files
that already exist (use --force to refetch/rebuild).

Usage:
    python scripts/download_models.py [--force]
"""
from __future__ import annotations

import argparse
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "resources" / "models" / "handwriting"
LANG_DIR = ROOT / "resources" / "models" / "language"
DICT_DIR = ROOT / "resources" / "dictionaries"

# (relative destination, url, expected min bytes)
FILES = [
    (
        MODELS_DIR / "hw-det.onnx",
        "https://huggingface.co/SWHL/RapidOCR/resolve/main/PP-OCRv4/ch_PP-OCRv4_det_infer.onnx",
        4_000_000,
    ),
    (
        MODELS_DIR / "hw-rec-fast.onnx",
        "https://huggingface.co/SWHL/RapidOCR/resolve/main/PP-OCRv4/ch_PP-OCRv4_rec_infer.onnx",
        9_000_000,
    ),
    (
        MODELS_DIR / "hw-rec-trocr-encoder.onnx",
        # fp32 encoder, NOT encoder_model_quantized.onnx: the quantized encoder
        # loses too much accuracy on real handwriting (IAM CER ~35-100% vs ~3%).
        "https://huggingface.co/Xenova/trocr-base-handwritten/resolve/main/onnx/encoder_model.onnx",
        300_000_000,
    ),
    (
        MODELS_DIR / "hw-rec-trocr-decoder.onnx",
        "https://huggingface.co/Xenova/trocr-base-handwritten/resolve/main/onnx/decoder_model_merged_quantized.onnx",
        220_000_000,
    ),
    (
        MODELS_DIR / "dictionary.txt",
        "https://raw.githubusercontent.com/PaddlePaddle/PaddleOCR/main/ppocr/utils/ppocr_keys_v1.txt",
        20_000,
    ),
    (
        MODELS_DIR / "tokenizer.json",
        "https://huggingface.co/Xenova/trocr-base-handwritten/resolve/main/tokenizer.json",
        1_000_000,
    ),
    (
        MODELS_DIR / "config.json",
        "https://huggingface.co/Xenova/trocr-base-handwritten/resolve/main/config.json",
        2_000,
    ),
    # --- Local neural grammar correction (T5-efficient-mini, int8 ONNX) -----
    (
        LANG_DIR / "gec-encoder.onnx",
        "https://huggingface.co/visheratin/t5-efficient-mini-grammar-correction/resolve/main/encoder_model_quantized.onnx",
        18_000_000,
    ),
    (
        LANG_DIR / "gec-decoder.onnx",
        "https://huggingface.co/visheratin/t5-efficient-mini-grammar-correction/resolve/main/init_decoder_model_quantized.onnx",
        30_000_000,
    ),
    (
        LANG_DIR / "gec-tokenizer.json",
        "https://huggingface.co/visheratin/t5-efficient-mini-grammar-correction/resolve/main/tokenizer.json",
        2_000_000,
    ),
    # --- Local semantic sentence embeddings (all-MiniLM-L6-v2, int8 ONNX) ---
    (
        LANG_DIR / "embed-model.onnx",
        "https://huggingface.co/Xenova/all-MiniLM-L6-v2/resolve/main/onnx/model_quantized.onnx",
        20_000_000,
    ),
    (
        LANG_DIR / "embed-tokenizer.json",
        "https://huggingface.co/Xenova/all-MiniLM-L6-v2/resolve/main/tokenizer.json",
        500_000,
    ),
]

# ---------------------------------------------------------------------------
# Dictionaries
# ---------------------------------------------------------------------------
# 1) Frequency-ordered English vocabulary (~46.7k words) from FrequencyWords
#    en_50k.txt, used for ranking correction candidates and trusting the top
#    ~13.6k common words as valid short words.
FREQ_URL = (
    "https://raw.githubusercontent.com/hermitdave/FrequencyWords/master/"
    "content/2018/en/en_50k.txt"
)
FREQ_DEST = DICT_DIR / "english_words.txt"
# Missing-apostrophe contractions, chat/slang tokens, single letters and a
# few misspellings that appear in en_50k — never treated as dictionary words.
FREQ_EXCLUDE = {
    "alot", "arent", "bc", "bro", "cant", "couldnt", "coz", "cuz", "didnt",
    "doesnt", "dont", "govt", "havent", "heres", "hes", "im", "isnt", "ive",
    "k", "lets", "occured", "okey", "r", "seperate", "shes", "shouldnt",
    "thats", "theres", "theyre", "tommorow", "u", "untill", "ur", "wasnt",
    "weve", "whats", "wheres", "whos", "wont", "wouldnt", "youre", "youve",
}

# 2) Large standard English guard dictionary (~360k words, length >= 5) from
#    dwyl/english-words words_alpha.txt. It protects longer/technical words
#    from false correction while short rare tokens remain correctable.
LARGE_DICT_URL = (
    "https://raw.githubusercontent.com/dwyl/english-words/master/words_alpha.txt"
)
LARGE_DICT_DEST = DICT_DIR / "english_dictionary.txt"
LARGE_DICT_EXCLUDE = {
    "approx", "arent", "couldnt", "didnt", "doesnt", "hadnt", "hasnt",
    "havent", "heres", "shouldnt", "thats", "theres", "theyre", "theyve",
    "untill", "wasnt", "werent", "whats", "wheres", "wholl", "wierd",
    "wouldnt", "youre", "youve",
}


def _download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "LexiAssist-model-setup/1.0"})
    with urllib.request.urlopen(req, timeout=600) as resp, open(tmp, "wb") as fh:
        while True:
            chunk = resp.read(1024 * 1024)
            if not chunk:
                break
            fh.write(chunk)
    tmp.replace(dest)


def _build_freq_wordlist(dest: Path, force: bool) -> bool:
    if dest.is_file() and not force and dest.stat().st_size >= 300_000:
        print(f"[skip] {dest.relative_to(ROOT)} ({dest.stat().st_size / 1e3:.0f} KB)")
        return True
    print(f"[get ] {dest.relative_to(ROOT)} <- {FREQ_URL}")
    tmp = dest.with_suffix(dest.suffix + ".raw")
    try:
        _download(FREQ_URL, tmp)
        counts: dict[str, int] = {}
        for line in tmp.read_text(encoding="utf-8", errors="ignore").splitlines():
            parts = line.split()
            if len(parts) < 2:
                continue
            word = parts[0].lower()
            if not (word.isascii() and word.isalpha()):
                continue
            if word in FREQ_EXCLUDE or word in counts:
                continue
            try:
                count = int(parts[1])
            except ValueError:
                continue
            counts[word] = count
        words = sorted(counts, key=lambda w: (-counts[w], w))
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text("\n".join(words) + "\n", encoding="utf-8")
        tmp.unlink(missing_ok=True)
        print(f"  done ({len(words)} words, frequency ordered)")
        return True
    except Exception as exc:
        tmp.unlink(missing_ok=True)
        print(f"  FAILED: {exc}", file=sys.stderr)
        return False


def _build_large_dictionary(dest: Path, force: bool) -> bool:
    if dest.is_file() and not force and dest.stat().st_size >= 2_000_000:
        print(f"[skip] {dest.relative_to(ROOT)} ({dest.stat().st_size / 1e6:.1f} MB)")
        return True
    print(f"[get ] {dest.relative_to(ROOT)} <- {LARGE_DICT_URL}")
    tmp = dest.with_suffix(dest.suffix + ".raw")
    try:
        _download(LARGE_DICT_URL, tmp)
        words: set[str] = set()
        for line in tmp.read_text(encoding="utf-8", errors="ignore").splitlines():
            word = line.strip().lower()
            if len(word) < 5 or not (word.isascii() and word.isalpha()):
                continue
            if word in LARGE_DICT_EXCLUDE:
                continue
            words.add(word)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text("\n".join(sorted(words)) + "\n", encoding="utf-8")
        tmp.unlink(missing_ok=True)
        print(f"  done ({len(words)} words)")
        return True
    except Exception as exc:
        tmp.unlink(missing_ok=True)
        print(f"  FAILED: {exc}", file=sys.stderr)
        return False


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="re-download existing files")
    args = parser.parse_args()

    ok = True
    for dest, url, min_size in FILES:
        if dest.is_file() and not args.force and dest.stat().st_size >= min_size:
            print(f"[skip] {dest.relative_to(ROOT)} ({dest.stat().st_size / 1e6:.1f} MB)")
            continue
        print(f"[get ] {dest.relative_to(ROOT)} <- {url}")
        try:
            _download(url, dest)
        except Exception as exc:
            print(f"  FAILED: {exc}", file=sys.stderr)
            ok = False
            continue
        size = dest.stat().st_size
        if size < min_size:
            print(f"  WARNING: only {size} bytes downloaded (expected >= {min_size})", file=sys.stderr)
            ok = False
        else:
            print(f"  done ({size / 1e6:.1f} MB)")
    ok = _build_freq_wordlist(FREQ_DEST, args.force) and ok
    ok = _build_large_dictionary(LARGE_DICT_DEST, args.force) and ok
    if ok:
        print("\nAll local models and dictionaries are ready.")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
