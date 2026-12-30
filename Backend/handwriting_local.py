"""Fully local handwriting OCR pipeline (no API keys, no network at runtime).

Architecture (all ONNX Runtime, models bundled in resources/models/handwriting):

    image bytes / PIL image
        -> preprocess (EXIF rotate, deskew, contrast, resize)
        -> text detection       hw-det.onnx          (DBNet, PP-OCRv4)
        -> line crops (perspective-corrected, height-normalised)
        -> fast recogniser     hw-rec-fast.onnx     (PP-OCRv4 rec, CTC, batched)
        -> confidence / sanity gate
              high confidence -> keep fast result
              low confidence  -> hw-rec-trocr-encoder/decoder.onnx (TrOCR base)
        -> optional dataset spell/reversal correction (correction_model.py)
        -> structured result {text, lines[{text, bbox, confidence, lineId, engine}]}
        -> SQLite hash cache (image sha256 -> result)

Model files are loaded lazily from disk and never downloaded at runtime. If they
are missing, callers get HandwritingUnavailable and the HTTP layer returns 503.
Run `python scripts/download_models.py` once during setup to fetch them.
"""
from __future__ import annotations

import hashlib
import io
import json
import logging
import os
import re
import sqlite3
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image, ImageOps

logger = logging.getLogger(__name__)

PIPELINE_VERSION = "local-hw-4"
BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parent
DEFAULT_MODELS_DIR = PROJECT_ROOT / "resources" / "models" / "handwriting"
CACHE_DB = BASE_DIR / "data" / "ocr_cache.sqlite"

# Environment overrides (all optional).
MODELS_DIR = Path(os.getenv("HW_MODELS_DIR", str(DEFAULT_MODELS_DIR)))


class HandwritingUnavailable(RuntimeError):
    """Raised when the bundled local models are missing or cannot be loaded."""


@dataclass
class _OcrLine:
    text: str
    bbox: tuple[int, int, int, int]  # x1, y1, x2, y2 in processed image pixels
    confidence: float
    engine: str  # "fast" | "trocr" | "trocr-full"


# --------------------------------------------------------------------------- #
# Lazy model sessions
# --------------------------------------------------------------------------- #

_sessions: dict[str, ort.InferenceSession] = {}
_session_lock = threading.Lock()
_fast_chars: list[str] | None = None
_tokenizer = None
_tokenizer_lock = threading.Lock()


def _model_path(name: str) -> Path:
    override = os.getenv(f"HW_{name.split('.')[0].replace('-', '_').upper()}_PATH")
    path = Path(override) if override else MODELS_DIR / name
    if not path.is_file():
        raise HandwritingUnavailable(
            f"Local handwriting model '{name}' was not found at {path}. "
            "Run 'python scripts/download_models.py' once to install the bundled models."
        )
    return path


def _providers() -> list:
    """ONNX Runtime execution providers.

    CPU is the default: it is fastest and most accurate for this pipeline on
    Apple Silicon/desktop CPUs (measured ~0.12 s/page here, vs ~3.9 s with
    CoreML graph partitioning). Set HW_PROVIDERS=CoreMLExecutionProvider to
    opt in, or HW_PROVIDERS=CUDAExecutionProvider on NVIDIA machines.
    """
    requested = os.getenv("HW_PROVIDERS", "").strip()
    if requested:
        return [p.strip() for p in requested.split(",") if p.strip()] + ["CPUExecutionProvider"]
    return ["CPUExecutionProvider"]


def _session(name: str) -> ort.InferenceSession:
    with _session_lock:
        if name in _sessions:
            return _sessions[name]
        path = _model_path(name)
        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        opts.intra_op_num_threads = max(1, min(os.cpu_count() or 4, 8))
        opts.inter_op_num_threads = 1
        providers = _providers()
        try:
            sess = ort.InferenceSession(str(path), sess_options=opts, providers=providers)
        except Exception as exc:  # e.g. CoreML unavailable for this graph
            logger.warning("Failed to create %s with %s (%s); retrying on CPU", name, providers, exc)
            sess = ort.InferenceSession(
                str(path), sess_options=opts, providers=["CPUExecutionProvider"]
            )
        _sessions[name] = sess
        return sess


def _rec_dictionary() -> list[str]:
    """CTC id -> char map for PP-OCR: ['blank'] + dict lines + [' ']."""
    global _fast_chars
    if _fast_chars is None:
        lines = _model_path("dictionary.txt").read_text(encoding="utf-8").splitlines()
        _fast_chars = ["blank"] + lines + [" "]
    return _fast_chars


def _trocr_tokenizer():
    global _tokenizer
    with _tokenizer_lock:
        if _tokenizer is None:
            path = _model_path("tokenizer.json")
            try:
                from tokenizers import Tokenizer  # type: ignore

                _tokenizer = Tokenizer.from_file(str(path))
            except Exception as exc:
                raise HandwritingUnavailable(
                    f"Could not load TrOCR tokenizer ({exc}). Install 'tokenizers>=0.20,<1.0'."
                ) from exc
        return _tokenizer


def _decode_trocr_ids(ids: list[int]) -> str:
    tok = _trocr_tokenizer()
    try:
        text = tok.decode(ids, skip_special_tokens=True)
    except Exception:
        text = tok.decode(ids)
    return " ".join(text.split())


# --------------------------------------------------------------------------- #
# Preprocessing
# --------------------------------------------------------------------------- #

def _load_bgr(image) -> np.ndarray:
    """Accept bytes / PIL image / numpy RGB or BGR array -> BGR uint8."""
    if isinstance(image, (bytes, bytearray)):
        try:
            pil = Image.open(io.BytesIO(bytes(image)))
            pil = ImageOps.exif_transpose(pil)
            pil = pil.convert("RGB")
        except Exception as exc:
            raise ValueError("Invalid or corrupted image.") from exc
        return cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)
    if isinstance(image, Image.Image):
        pil = ImageOps.exif_transpose(image).convert("RGB")
        return cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)
    if isinstance(image, np.ndarray):
        if image.ndim == 2:
            return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        if image.shape[2] == 4:
            return cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
        return image.copy()
    raise ValueError("Unsupported image input type.")


def _estimate_skew(gray: np.ndarray) -> float:
    """Projection-profile deskew angle estimate in degrees (0 if upright)."""
    h, w = gray.shape[:2]
    if h < 40 or w < 40:
        return 0.0
    scale = min(1.0, 700.0 / max(h, w))
    small = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    blur = cv2.GaussianBlur(small, (3, 3), 0)
    _, ink = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    ink = (ink > 0).astype(np.float32)
    if ink.sum() < 200:
        return 0.0
    sh, sw = ink.shape
    center = (sw / 2.0, sh / 2.0)

    def score(angle: float) -> float:
        m = cv2.getRotationMatrix2D(center, angle, 1.0)
        rot = cv2.warpAffine(ink, m, (sw, sh), flags=cv2.INTER_NEAREST, borderValue=0)
        proj = rot.sum(axis=1)
        return float(np.sum((proj[1:] - proj[:-1]) ** 2))

    best_angle, best_score = 0.0, score(0.0)
    for angle in np.arange(-10.0, 10.01, 1.0):
        s = score(float(angle))
        if s > best_score:
            best_angle, best_score = float(angle), s
    coarse = best_angle
    for angle in np.arange(coarse - 0.75, coarse + 0.76, 0.25):
        s = score(float(angle))
        if s > best_score:
            best_angle, best_score = float(angle), s
    return best_angle if abs(best_angle) >= 0.5 else 0.0


def _rotate_bound(img: np.ndarray, angle: float) -> np.ndarray:
    h, w = img.shape[:2]
    center = (w / 2.0, h / 2.0)
    m = cv2.getRotationMatrix2D(center, angle, 1.0)
    cos, sin = abs(m[0, 0]), abs(m[0, 1])
    nw, nh = int(h * sin + w * cos), int(h * cos + w * sin)
    m[0, 2] += nw / 2.0 - center[0]
    m[1, 2] += nh / 2.0 - center[1]
    return cv2.warpAffine(
        img, m, (nw, nh), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT,
        borderValue=(255, 255, 255),
    )


def _preprocess(bgr: np.ndarray, *, max_side: int = 1600) -> tuple[np.ndarray, float]:
    """Deskew, boost local contrast, limit size. Returns (image, skew_degrees)."""
    h, w = bgr.shape[:2]
    scale = min(1.0, max_side / float(max(h, w)))
    if scale < 1.0:
        bgr = cv2.resize(bgr, (int(round(w * scale)), int(round(h * scale))), interpolation=cv2.INTER_AREA)

    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    angle = _estimate_skew(gray)
    if angle:
        bgr = _rotate_bound(bgr, angle)

    # Gentle CLAHE on luminance: helps faint pencil photos without hurting crisp ink.
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l = clahe.apply(l)
    bgr = cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2BGR)
    return bgr, angle


# --------------------------------------------------------------------------- #
# Text detection (DBNet / PP-OCRv4 det)
# --------------------------------------------------------------------------- #

def _detect_lines(img: np.ndarray) -> list[tuple[np.ndarray, tuple[int, int, int, int]]]:
    """Return ordered list of (perspective crop, bbox) for text line boxes."""
    h, w = img.shape[:2]
    ratio = min(1.0, 1280.0 / max(h, w))
    nw = max(32, int(round(w * ratio / 32.0) * 32))
    nh = max(32, int(round(h * ratio / 32.0) * 32))
    resized = cv2.resize(img, (nw, nh)) if (nw, nh) != (w, h) else img

    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    x = resized.astype(np.float32) / 255.0
    x = (x - mean) / std
    x = np.ascontiguousarray(x.transpose(2, 0, 1)[None, ...])

    sess = _session("hw-det.onnx")
    try:
        prob = sess.run(None, {sess.get_inputs()[0].name: x})[0][0, 0]
    except Exception as exc:
        raise HandwritingUnavailable(f"Handwriting text detection failed: {exc}") from exc

    thresh = float(os.getenv("HW_DET_THRESH", "0.3"))
    box_thresh = float(os.getenv("HW_DET_BOX_THRESH", "0.5"))
    unclip_ratio = float(os.getenv("HW_DET_UNCLIP", "1.7"))

    bitmap = (prob > thresh).astype(np.uint8) * 255
    contours, _ = cv2.findContours(bitmap, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    boxes: list[tuple[tuple[float, float], tuple[float, float], float, float]] = []
    ph, pw = prob.shape
    sx, sy = w / float(pw), h / float(ph)
    for contour in contours:
        if len(contour) < 4:
            continue
        rect = cv2.minAreaRect(contour)
        (cx, cy), (bw, bh), angle = rect
        if min(bw, bh) < 3:
            continue
        # Mean probability inside the contour as the box score.
        mask = np.zeros(prob.shape, np.uint8)
        cv2.drawContours(mask, [contour], -1, 1, thickness=-1)
        score = float(cv2.mean(prob, mask)[0])
        if score < box_thresh:
            continue
        area = bw * bh
        perimeter = 2.0 * (bw + bh)
        distance = area * unclip_ratio / max(perimeter, 1e-3)
        ew, eh = bw + 2.0 * distance, bh + 2.0 * distance
        if min(ew, eh) < 5:
            continue
        cx, cy = cx * sx, cy * sy
        ew, eh = ew * sx, eh * sy
        boxes.append(((cx, cy), (ew, eh), angle, score))

    # Reading order: group boxes into rows by vertical overlap, then left-to-right.
    def box_rect(item):
        (cx, cy), (bw, bh), angle, score = item
        pts = cv2.boxPoints(((cx, cy), (bw, bh), angle))
        xs, ys = pts[:, 0], pts[:, 1]
        return float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())

    entries = [(b, box_rect(b), b[0][1]) for b in boxes]
    entries.sort(key=lambda e: (e[2], e[1][0]))
    rows: list[list] = []
    for entry in entries:
        rect = entry[1]
        placed = False
        for row in rows:
            rcy = sum(e[2] for e in row) / len(row)
            heights = [max(1.0, e[1][3] - e[1][1]) for e in row]
            if abs(entry[2] - rcy) <= 0.6 * float(np.median(heights)):
                row.append(entry)
                placed = True
                break
        if not placed:
            rows.append([entry])
    rows.sort(key=lambda row: min(e[1][1] for e in row))

    # Handwriting (especially cursive) often makes DBNet return several
    # word/phrase fragments on the same baseline. Merge every row into one
    # full-line strip so TrOCR sees the whole sentence, not isolated words.
    rects: list[tuple[int, int, int, int]] = []
    for row in rows:
        x1 = min(e[1][0] for e in row)
        y1 = min(e[1][1] for e in row)
        x2 = max(e[1][2] for e in row)
        y2 = max(e[1][3] for e in row)
        line_h = y2 - y1
        if x2 - x1 < 8 or line_h < 8:
            continue
        # A little horizontal breathing room (words near edges) and vertical pad.
        pad_x = int(round(line_h * 0.35))
        pad_y = int(round(line_h * 0.12))
        cx1 = max(0, int(np.floor(x1)) - pad_x)
        cy1 = max(0, int(np.floor(y1)) - pad_y)
        cx2 = min(w, int(np.ceil(x2)) + pad_x)
        cy2 = min(h, int(np.ceil(y2)) + pad_y)
        if cx2 - cx1 < 8 or cy2 - cy1 < 8:
            continue
        rects.append((cx1, cy1, cx2, cy2))

    def _area(r):
        return max(0, r[2] - r[0]) * max(0, r[3] - r[1])

    def _overlap(a, b):
        x1, y1 = max(a[0], b[0]), max(a[1], b[1])
        x2, y2 = min(a[2], b[2]), min(a[3], b[3])
        return max(0, x2 - x1) * max(0, y2 - y1)

    # Drop tiny speckle rows (e.g. noise detected inside a text line) and rows
    # fully contained inside a real line's box.
    if len(rects) > 1:
        med_h = float(np.median([r[3] - r[1] for r in rects]))
        kept = []
        for i, r in enumerate(rects):
            if (r[3] - r[1]) < max(8.0, 0.35 * med_h):
                continue
            area = _area(r)
            contained = any(
                j != i and area > 0 and _overlap(r, other) / area > 0.6
                for j, other in enumerate(rects)
            )
            if not contained:
                kept.append(r)
        rects = kept

    ordered: list[tuple[np.ndarray, tuple[int, int, int, int]]] = []
    for (cx1, cy1, cx2, cy2) in rects:
        ordered.append((img[cy1:cy2, cx1:cx2].copy(), (cx1, cy1, cx2, cy2)))
    return ordered


def _order_points(pts: np.ndarray) -> np.ndarray:
    rect = np.zeros((4, 2), dtype=np.float32)
    s = pts.sum(axis=1)
    d = np.diff(pts, axis=1).reshape(-1)
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]
    rect[1] = pts[np.argmin(d)]
    rect[3] = pts[np.argmax(d)]
    return rect


def _crop_from_rect(img: np.ndarray, box) -> tuple[np.ndarray, tuple[int, int, int, int]] | None:
    (cx, cy), (bw, bh), angle, _score = box
    h, w = img.shape[:2]
    pts = cv2.boxPoints(((cx, cy), (bw, bh), angle)).astype(np.float32)
    pts = _order_points(pts)
    tl, tr, br, bl = pts
    width = int(round(max(np.linalg.norm(tr - tl), np.linalg.norm(br - bl))))
    height = int(round(max(np.linalg.norm(bl - tl), np.linalg.norm(br - tr))))
    if width < 8 or height < 8:
        return None
    dst = np.array(
        [[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]], dtype=np.float32
    )
    matrix = cv2.getPerspectiveTransform(pts, dst)
    crop = cv2.warpPerspective(
        img, matrix, (width, height), flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT, borderValue=(255, 255, 255),
    )
    pad = max(3, int(round(height * 0.08)))
    crop = cv2.copyMakeBorder(crop, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=(255, 255, 255))
    x1 = max(0, int(np.floor(pts[:, 0].min())))
    y1 = max(0, int(np.floor(pts[:, 1].min())))
    x2 = min(w, int(np.ceil(pts[:, 0].max())))
    y2 = min(h, int(np.ceil(pts[:, 1].max())))
    return crop, (x1, y1, x2, y2)


def _fallback_detect_lines(img: np.ndarray) -> list[tuple[np.ndarray, tuple[int, int, int, int]]]:
    """Projection-profile line segmentation if DBNet finds nothing (clean pages)."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, ink = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    ink = (ink > 0).astype(np.uint8)
    rows = ink.sum(axis=1)
    active = rows > max(3, int(ink.shape[1] * 0.004))
    bands: list[tuple[int, int]] = []
    start = None
    gap = 0
    for y, on in enumerate(active):
        if on:
            if start is None:
                start = y
            gap = 0
        elif start is not None:
            gap += 1
            if gap > max(6, int(ink.shape[0] * 0.012)):
                bands.append((start, y - gap + 1))
                start, gap = None, 0
    if start is not None:
        bands.append((start, len(active) - gap))

    out = []
    for y1, y2 in bands:
        if y2 - y1 < 8:
            continue
        band = ink[y1:y2]
        cols = band.sum(axis=0) > 0
        xs = np.where(cols)[0]
        if len(xs) == 0:
            continue
        x1, x2 = int(xs[0]), int(xs[-1]) + 1
        if x2 - x1 < 8:
            continue
        pad_y = max(4, int((y2 - y1) * 0.12))
        pad_x = max(4, int((y2 - y1) * 0.2))
        cy1, cy2 = max(0, y1 - pad_y), min(img.shape[0], y2 + pad_y)
        cx1, cx2 = max(0, x1 - pad_x), min(img.shape[1], x2 + pad_x)
        out.append((img[cy1:cy2, cx1:cx2].copy(), (cx1, cy1, cx2, cy2)))
    return out


# --------------------------------------------------------------------------- #
# Fast recogniser (PP-OCRv4 rec, CTC, batched)
# --------------------------------------------------------------------------- #

def _fast_rec_batch(crops: list[np.ndarray]) -> list[tuple[str, float]]:
    if not crops:
        return []
    chars = _rec_dictionary()
    rec_h = 48
    prepped = []
    for crop in crops:
        ch, cw = crop.shape[:2]
        nw = max(16, int(round(cw * (rec_h / float(max(ch, 1))))))
        # Extremely wide handwritten lines: keep all detail instead of shrinking to 320.
        nw = min(nw, 2400)
        resized = cv2.resize(crop, (nw, rec_h), interpolation=cv2.INTER_LINEAR)
        arr = resized.astype(np.float32) / 255.0
        arr = (arr - 0.5) / 0.5
        prepped.append(np.ascontiguousarray(arr.transpose(2, 0, 1)))
    max_w = max(a.shape[2] for a in prepped)
    max_w = int(np.ceil(max_w / 8.0) * 8)
    batch = np.zeros((len(prepped), 3, rec_h, max_w), dtype=np.float32)
    for i, a in enumerate(prepped):
        batch[i, :, :, : a.shape[2]] = a

    sess = _session("hw-rec-fast.onnx")
    try:
        preds = sess.run(None, {sess.get_inputs()[0].name: batch})[0]
    except Exception as exc:
        raise HandwritingUnavailable(f"Fast handwriting recognition failed: {exc}") from exc

    results: list[tuple[str, float]] = []
    for b in range(preds.shape[0]):
        seq = preds[b]
        if seq.size == 0:
            results.append(("", 0.0))
            continue
        idxs = seq.argmax(axis=1)
        probs = seq.max(axis=1)
        out_chars: list[str] = []
        confs: list[float] = []
        prev = -1
        for t, idx in enumerate(idxs.tolist()):
            if idx == 0 or idx == prev:
                prev = idx
                continue
            if 0 <= idx < len(chars):
                out_chars.append(chars[idx] if idx != 0 else "")
                confs.append(float(probs[t]))
            prev = idx
        text = "".join(out_chars).strip()
        conf = float(np.mean(confs)) if confs else 0.0
        results.append((text, conf))
    return results


# --------------------------------------------------------------------------- #
# Accurate fallback (TrOCR base handwritten, ONNX encoder + merged decoder)
# --------------------------------------------------------------------------- #

def _softmax(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float64)
    x = x - x.max()
    e = np.exp(x)
    return e / e.sum()


_TROCR_LAYERS = 12
_TROCR_HEADS = 16
_TROCR_HEAD_DIM = 64


def _trocr_line(crop: np.ndarray, max_new_tokens: int = 64) -> tuple[str, float]:
    enc = _session("hw-rec-trocr-encoder.onnx")
    dec = _session("hw-rec-trocr-decoder.onnx")
    resized = cv2.resize(crop, (384, 384), interpolation=cv2.INTER_AREA)
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    rgb = (rgb - 0.5) / 0.5
    pixels = np.ascontiguousarray(rgb.transpose(2, 0, 1)[None, ...])
    try:
        hidden = enc.run(None, {enc.get_inputs()[0].name: pixels})[0]
    except Exception as exc:
        raise HandwritingUnavailable(f"TrOCR encoder failed: {exc}") from exc

    batch = 1
    seq_len = int(hidden.shape[1])
    dec_input_names = [i.name for i in dec.get_inputs()]
    decoder_start = 2  # </s>
    eos = 2

    def base_feeds() -> dict[str, np.ndarray]:
        feeds: dict[str, np.ndarray] = {
            "encoder_hidden_states": hidden,
            "use_cache_branch": np.array([False]),
        }
        for i in range(_TROCR_LAYERS):
            for kv in ("decoder.key", "decoder.value", "encoder.key", "encoder.value"):
                feeds[f"past_key_values.{i}.{kv}"] = np.zeros(
                    (batch, _TROCR_HEADS, 0, _TROCR_HEAD_DIM), dtype=np.float32
                )
        return feeds

    feeds = base_feeds()
    feeds["input_ids"] = np.array([[decoder_start]], dtype=np.int64)
    outputs = dec.run(None, {n: feeds[n] for n in dec_input_names if n in feeds})
    out_names = [o.name for o in dec.get_outputs()]
    logits = outputs[0][0, -1]
    generated: list[int] = []
    confs: list[float] = []
    first_past = {name: val for name, val in zip(out_names[1:], outputs[1:])}
    # Cross-attention encoder KV is computed once on the first step. The
    # merged cached decoder branch returns zero placeholders for encoder KV,
    # so keep the first-step cross KV for every subsequent step.
    enc_kv = {}
    for i in range(_TROCR_LAYERS):
        for kv in ("encoder.key", "encoder.value"):
            enc_kv[f"past_key_values.{i}.{kv}"] = first_past[f"present.{i}.{kv}"]
    dec_kv = {}
    for i in range(_TROCR_LAYERS):
        for kv in ("decoder.key", "decoder.value"):
            dec_kv[f"past_key_values.{i}.{kv}"] = first_past[f"present.{i}.{kv}"]
    for step in range(max_new_tokens):
        probs = _softmax(logits)
        next_id = int(np.argmax(probs))
        if next_id == eos:
            break
        generated.append(next_id)
        confs.append(float(probs[next_id]))
        if step == max_new_tokens - 1:
            break
        next_feeds = {
            "input_ids": np.array([[next_id]], dtype=np.int64),
            "encoder_hidden_states": hidden,
            "use_cache_branch": np.array([True]),
        }
        next_feeds.update(enc_kv)
        next_feeds.update(dec_kv)
        outputs = dec.run(None, next_feeds)
        logits = outputs[0][0, -1]
        latest = {name: val for name, val in zip(out_names[1:], outputs[1:])}
        for i in range(_TROCR_LAYERS):
            for kv in ("decoder.key", "decoder.value"):
                dec_kv[f"past_key_values.{i}.{kv}"] = latest[f"present.{i}.{kv}"]

    text = _decode_trocr_ids(generated)
    conf = float(np.mean(confs)) if confs else 0.0
    return text.strip(), conf


def _trocr_recognize(crop: np.ndarray) -> tuple[str, float]:
    # TrOCR handles full line crops best (IAM line test: 3.3% CER whole-line
    # vs 9.9% when splitting long lines into chunks), so keep the crop intact.
    return _trocr_line(crop)


# --------------------------------------------------------------------------- #
# Fallback gate
# --------------------------------------------------------------------------- #

def _needs_trocr(text: str, confidence: float, threshold: float, mode: str) -> bool:
    if mode == "always":
        return True
    if mode == "never":
        return False
    t = text.strip()
    if not t:
        return True
    if confidence < threshold:
        return True
    visible = [c for c in t if not c.isspace()]
    if not visible:
        return True
    non_ascii = sum(1 for c in visible if ord(c) > 127) / len(visible)
    if non_ascii > 0.15:  # Chinese-script leak on an English handwriting page
        return True
    alnum = sum(1 for c in visible if c.isalnum()) / len(visible)
    if alnum < 0.7:
        return True
    # Note: do NOT fall back just because words are not in the dictionary —
    # learner misspellings (e.g. "rad", "lik") are exactly what this app is
    # meant to read and correct.
    return False


# --------------------------------------------------------------------------- #
# Hash cache (SQLite)
# --------------------------------------------------------------------------- #

_cache_lock = threading.Lock()


def _cache_enabled() -> bool:
    return os.getenv("HW_CACHE", "1") not in ("0", "false", "False")


def _cache_init() -> sqlite3.Connection:
    CACHE_DB.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(CACHE_DB, timeout=5.0)
    conn.execute(
        "CREATE TABLE IF NOT EXISTS ocr_cache ("
        "key TEXT PRIMARY KEY, result TEXT NOT NULL, created_at REAL NOT NULL)"
    )
    return conn


def _cache_get(key: str) -> dict | None:
    if not _cache_enabled():
        return None
    try:
        with _cache_lock:
            conn = _cache_init()
            try:
                row = conn.execute("SELECT result FROM ocr_cache WHERE key = ?", (key,)).fetchone()
            finally:
                conn.close()
        if row:
            return json.loads(row[0])
    except Exception as exc:
        logger.debug("OCR cache read failed: %s", exc)
    return None


def _cache_put(key: str, result: dict) -> None:
    if not _cache_enabled():
        return
    try:
        with _cache_lock:
            conn = _cache_init()
            try:
                conn.execute(
                    "INSERT OR REPLACE INTO ocr_cache(key, result, created_at) VALUES (?, ?, ?)",
                    (key, json.dumps(result, ensure_ascii=False), time.time()),
                )
                conn.execute(
                    "DELETE FROM ocr_cache WHERE key NOT IN "
                    "(SELECT key FROM ocr_cache ORDER BY created_at DESC LIMIT 200)"
                )
                conn.commit()
            finally:
                conn.close()
    except Exception as exc:
        logger.debug("OCR cache write failed: %s", exc)


# --------------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------------- #

def recognize_page(image, *, fallback: str | None = None, use_cache: bool = True) -> dict:
    """Recognise handwriting in a page photo.

    Returns:
      {
        "text": "...",
        "lines": [{"text", "bbox", "confidence", "lineId", "engine"}],
        "meta": {"engine", "timings_ms", "cached", "fallback_mode", ...}
      }
    """
    started = time.perf_counter()
    mode = (fallback if fallback is not None else os.getenv("HW_FALLBACK_MODE", "auto")).lower()
    if mode not in ("auto", "always", "never"):
        mode = "auto"
    # PP-OCR's fast recogniser is a printed-text model: on real IAM handwriting
    # its confidence is ~0.5-0.86, while TrOCR-base (fp32 encoder + quantized
    # decoder) reaches ~3% CER. A 0.90 gate therefore routes real handwriting
    # to TrOCR while very clean/neat pages can still use the ~25 ms fast path.
    threshold = float(os.getenv("HW_FAST_CONFIDENCE", "0.90"))

    raw = bytes(image) if isinstance(image, (bytes, bytearray)) else None
    if raw is None:
        # Hash pixel data for PIL/ndarray inputs too.
        arr = _load_bgr(image)
        raw = arr.tobytes()
    cache_key = (
        hashlib.sha256(raw).hexdigest()
        + ":" + PIPELINE_VERSION
        + f":{mode}:{threshold}"
    )
    if use_cache:
        cached = _cache_get(cache_key)
        if cached is not None:
            cached.setdefault("meta", {})["cached"] = True
            return cached

    bgr = _load_bgr(image)

    timings: dict[str, float] = {}
    t0 = time.perf_counter()
    processed, skew = _preprocess(bgr)
    timings["preprocess"] = round((time.perf_counter() - t0) * 1000, 1)

    t0 = time.perf_counter()
    detected = _detect_lines(processed)
    if not detected:
        detected = _fallback_detect_lines(processed)
    timings["detect"] = round((time.perf_counter() - t0) * 1000, 1)

    if not detected:
        # Last resort: try TrOCR on the whole page as one line only when fallback allows.
        if mode != "never":
            t0 = time.perf_counter()
            text, conf = _trocr_recognize(processed)
            timings["recognize"] = round((time.perf_counter() - t0) * 1000, 1)
            lines = []
            if text:
                lines.append({
                    "text": text,
                    "bbox": [0, 0, int(processed.shape[1]), int(processed.shape[0])],
                    "confidence": round(conf, 4),
                    "lineId": 0,
                    "engine": "trocr-full",
                })
            result = {
                "text": text,
                "lines": lines,
                "meta": {
                    "engine": "trocr-full",
                    "timings_ms": timings,
                    "cached": False,
                    "fallback_mode": mode,
                    "skew_degrees": round(skew, 2),
                    "fast_threshold": threshold,
                },
            }
            if use_cache:
                _cache_put(cache_key, result)
            return result
        result = {
            "text": "", "lines": [],
            "meta": {"engine": "none", "timings_ms": timings, "cached": False,
                     "fallback_mode": mode, "skew_degrees": round(skew, 2)},
        }
        return result

    crops = [c for c, _ in detected]
    boxes = [b for _, b in detected]
    t0 = time.perf_counter()
    fast = _fast_rec_batch(crops)
    timings["recognize_fast"] = round((time.perf_counter() - t0) * 1000, 1)

    fallback_count = 0
    fallback_ms = 0.0
    lines_out: list[dict] = []
    for i, ((crop, box), (ftext, fconf)) in enumerate(zip(detected, fast)):
        engine = "fast"
        text, conf = ftext, fconf
        if _needs_trocr(ftext, fconf, threshold, mode):
            fallback_count += 1
            tf = time.perf_counter()
            ttext, tconf = _trocr_recognize(crop)
            fallback_ms += (time.perf_counter() - tf) * 1000
            # Quantized TrOCR can occasionally hallucinate a longer line with
            # low token confidence; accept it only when it looks credible.
            if ttext and (tconf >= 0.30 or not ftext):
                text, conf, engine = ttext, tconf, "trocr"
            elif ftext:
                # Keep the fast result if TrOCR is empty/unreliable.
                text, conf, engine = ftext, fconf, "fast"
            else:
                text, conf, engine = "", 0.0, "trocr"
        if not text.strip():
            continue
        x1, y1, x2, y2 = box
        lines_out.append({
            "text": text.strip(),
            "bbox": [int(x1), int(y1), int(x2), int(y2)],
            "confidence": round(float(conf), 4),
            "lineId": len(lines_out),
            "engine": engine,
        })
    if fallback_count:
        timings["recognize_fallback"] = round(fallback_ms, 1)

    # The fast CTC model often drops inter-word spaces on handwriting; restore
    # them only for fast-engine lines (TrOCR output already keeps spacing).
    if any(line["engine"] == "fast" for line in lines_out):
        try:
            from correction_model import restore_spaces

            for line in lines_out:
                if line["engine"] == "fast":
                    line["text"] = restore_spaces(line["text"])
        except Exception:
            pass

    timings["total"] = round((time.perf_counter() - started) * 1000, 1)

    engines = {line["engine"] for line in lines_out}
    overall_engine = "fast" if engines <= {"fast"} else ("trocr" if engines == {"trocr"} else "hybrid")
    if not engines:
        overall_engine = "none"
    result = {
        "text": "\n".join(line["text"] for line in lines_out),
        "lines": lines_out,
        "meta": {
            "engine": overall_engine,
            "timings_ms": timings,
            "cached": False,
            "fallback_mode": mode,
            "fallback_lines": fallback_count,
            "skew_degrees": round(skew, 2),
            "fast_threshold": threshold,
        },
    }
    if use_cache:
        _cache_put(cache_key, result)
    return result


def recognize_crop(image) -> dict:
    """Recognise a single pre-cropped text line (TrOCR)."""
    bgr = _load_bgr(image)
    started = time.perf_counter()
    text, conf = _trocr_recognize(bgr)
    return {
        "text": text,
        "confidence": round(conf, 4),
        "engine": "trocr",
        "meta": {"timings_ms": {"total": round((time.perf_counter() - started) * 1000, 1)}},
    }


def clear_cache() -> int:
    """Delete all cached OCR results; returns number removed."""
    try:
        with _cache_lock:
            conn = _cache_init()
            try:
                cur = conn.execute("DELETE FROM ocr_cache")
                conn.commit()
                return cur.rowcount
            finally:
                conn.close()
    except Exception:
        return 0


def models_available() -> bool:
    names = (
        "hw-det.onnx",
        "hw-rec-fast.onnx",
        "hw-rec-trocr-encoder.onnx",
        "hw-rec-trocr-decoder.onnx",
        "dictionary.txt",
        "tokenizer.json",
    )
    return all((MODELS_DIR / n).is_file() for n in names)
