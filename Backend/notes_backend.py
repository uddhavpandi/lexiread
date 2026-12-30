"""Notes Converter / Reading Support routes.

Features (learning support only, no dyslexia detection/diagnosis):
- Syllabify typed text (pyphen) for an easy-reading view.
- Extract text from uploaded PDF / DOCX / TXT documents (local).
- Handwritten-image OCR runs fully locally (ONNX models bundled in
  resources/models/handwriting; no API key, no network at runtime).
- Save exported reading-view PDFs and serve them back (Conversion History).
- Conversion History: only the latest 5 outputs are kept; the 6th conversion
  permanently deletes the oldest record (and its saved PDF, if any).
"""
import asyncio
import io
import json
import logging
import os
import time
import zipfile
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path

import fitz  # PyMuPDF
import pyphen
from dotenv import load_dotenv
from fastapi import APIRouter, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel

load_dotenv()

router = APIRouter(prefix="/notes", tags=["Notes Converter"])

BASE_DIR = Path(__file__).resolve().parent
PDF_FOLDER = BASE_DIR / "data" / "pdfs"
PDF_FOLDER.mkdir(parents=True, exist_ok=True)
HISTORY_FILE = BASE_DIR / "data" / "history.json"
MAX_HISTORY = 5  # only the previous 5 outputs are ever kept

logger = logging.getLogger(__name__)

_dic = pyphen.Pyphen(lang="en_US")


class TextRequest(BaseModel):
    text: str


class RecordRequest(BaseModel):
    source: str = "text"  # text | document | handwriting | error-check
    text: str


class AttachPdfRequest(BaseModel):
    record_id: str
    filename: str


def process_text_to_syllables(text: str):
    """Split text into words and a syllable-broken version of each word."""
    raw_words = [w for w in text.split() if w.strip()]
    syllables_list = [_dic.inserted(w).replace("-", " - ") for w in raw_words]
    return raw_words, syllables_list


def _extract_docx(content: bytes) -> str:
    """Read a .docx (a zip of XML) with the standard library — no extra deps."""
    with zipfile.ZipFile(io.BytesIO(content)) as zf:
        xml_bytes = zf.read("word/document.xml")
    root = ET.fromstring(xml_bytes)
    ns = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}t"
    paragraphs = []
    for para in root.iter(f"{ns[:-1]}p"):
        text = "".join(node.text or "" for node in para.iter(ns))
        if text.strip():
            paragraphs.append(text)
    return "\n".join(paragraphs)


def _result(text: str):
    """Build the flat word/syllable lists PLUS paragraph structure.

    One Enter in the source = one paragraph (one line break) in every
    output — reading view, PDF and .txt download all preserve it.
    """
    paragraphs = []
    all_words, all_syllables = [], []
    for line in text.splitlines():
        if not line.strip():
            continue
        words, syllables = process_text_to_syllables(line.strip())
        if not words:
            continue
        paragraphs.append({"text": " ".join(words), "words": words, "syllables": syllables})
        all_words.extend(words)
        all_syllables.extend(syllables)
    extracted = "\n".join(p["text"] for p in paragraphs)
    return {
        "status": "success",
        "extracted_text": extracted,
        "words": all_words,
        "syllables": all_syllables,
        "paragraphs": paragraphs,
    }


# ---------------- Conversion History (latest 5 outputs only) ----------------

def _load_history():
    try:
        data = json.loads(HISTORY_FILE.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else []
    except Exception:
        return []


def _save_history(records):
    HISTORY_FILE.parent.mkdir(parents=True, exist_ok=True)
    HISTORY_FILE.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")


def _trim_history(records):
    """Per user: keep only their newest MAX_HISTORY records (oldest-first list);
    dropped records and their saved PDFs are deleted permanently."""
    by_user = {}
    for record in records:
        by_user.setdefault(record.get("user_id"), []).append(record)
    dropped_ids = set()
    for user_records in by_user.values():
        for dropped in user_records[:-MAX_HISTORY] if len(user_records) > MAX_HISTORY else []:
            dropped_ids.add(dropped["id"])
            pdf_name = dropped.get("pdf_filename")
            if pdf_name:
                try:
                    (PDF_FOLDER / Path(pdf_name).name).unlink(missing_ok=True)
                except Exception:
                    pass
    return [r for r in records if r["id"] not in dropped_ids]


def _trim_legacy_pdfs():
    pdfs = sorted(PDF_FOLDER.glob("*.pdf"), key=lambda p: p.stat().st_mtime)
    for old in pdfs[:-MAX_HISTORY] if len(pdfs) > MAX_HISTORY else []:
        old.unlink(missing_ok=True)


@router.post("/syllabify")
async def get_syllables(req: TextRequest):
    """Typed-text tab: return words + syllable view for the reader."""
    if not req.text.strip():
        return {"status": "success", "syllables": [], "words": [], "extracted_text": "", "paragraphs": []}
    return _result(req.text)


@router.post("/extract-document")
async def extract_document(file: UploadFile = File(...)):
    """Extract readable text from an uploaded PDF (text layer) or TXT file."""
    name = (file.filename or "").lower()
    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Empty file.")

    try:
        if name.endswith(".pdf"):
            full_text = ""
            with fitz.open(stream=content, filetype="pdf") as doc:
                for page in doc:
                    full_text += page.get_text("text") + " "
            cleaned = "\n".join(
                " ".join(line.split()) for line in full_text.splitlines() if line.strip()
            )
            if not cleaned:
                raise HTTPException(
                    status_code=400,
                    detail="This PDF looks like scanned images (no text layer). "
                    "Please use the Handwritten tab with a photo/screenshot instead.",
                )
            return _result(cleaned)
        if name.endswith(".docx"):
            cleaned = _extract_docx(content).strip()
            if not cleaned:
                raise HTTPException(status_code=400, detail="No readable text found in this document.")
            return _result(cleaned)
        if name.endswith((".txt", ".md")):
            return _result(content.decode("utf-8", errors="ignore"))
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Could not read this file: {e}")

    raise HTTPException(status_code=400, detail="Only .pdf, .docx and .txt files are supported.")


@router.post("/trocr")
async def handle_vision_ocr(file: UploadFile = File(...)):
    """Handwritten photo -> text, using the local ONNX OCR pipeline."""
    img_bytes = await file.read()
    if not img_bytes:
        raise HTTPException(status_code=400, detail="Empty image file.")
    if file.content_type and not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Please upload an image of your handwriting.")

    from handwriting_local import HandwritingUnavailable, recognize_page
    from language_checker import check_text

    try:
        result = await asyncio.to_thread(recognize_page, img_bytes)
    except HandwritingUnavailable as e:
        raise HTTPException(status_code=503, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.exception("Local handwriting OCR failed")
        raise HTTPException(status_code=500, detail=f"Handwriting OCR failed: {e}")

    final_text = str(result.get("text", "")).strip()
    if not final_text:
        raise HTTPException(status_code=400, detail="No text detected in image.")
    # Local spelling + grammar correction so the reading view shows clean,
    # grammatically correct text; the semantic model guards meaning.
    check = await asyncio.to_thread(check_text, final_text)
    final_text = check["corrected_text"]
    out = _result(final_text)
    out["lines"] = result.get("lines", [])
    out["ocr_meta"] = result.get("meta", {})
    out["language_meta"] = check.get("meta", {})
    return out


@router.post("/save-pdf")
async def save_pdf(file: UploadFile = File(...)):
    """Save an exported reading-view PDF so it appears in Conversion History."""
    filename = Path(file.filename or "export.pdf").name
    if not filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files can be saved.")
    (PDF_FOLDER / filename).write_bytes(await file.read())
    _trim_legacy_pdfs()
    return {"status": "success", "filename": filename}


@router.post("/record-conversion")
async def record_conversion(req: RecordRequest, request: Request):
    """Record one conversion output in the logged-in user's Conversion
    History (their latest 5 outputs are kept)."""
    from auth_backend import require_user

    user = require_user(request)
    text = req.text.strip()
    if not text:
        raise HTTPException(status_code=400, detail="Nothing to save yet.")
    records = _load_history()
    record = {
        "id": str(int(time.time() * 1000)),
        "user_id": user["id"],
        "source": req.source,
        "text": text,
        "pdf_filename": None,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    records.append(record)
    records = _trim_history(records)
    _save_history(records)
    mine = [r for r in records if r.get("user_id") == user["id"]]
    return {"status": "success", "record": record, "history": list(reversed(mine))}


@router.post("/history/attach-pdf")
async def attach_pdf(req: AttachPdfRequest, request: Request):
    """Attach a saved PDF to the owner's Conversion History record."""
    from auth_backend import require_user

    user = require_user(request)
    records = _load_history()
    filename = Path(req.filename).name
    for record in records:
        if record["id"] == req.record_id and record.get("user_id") == user["id"]:
            record["pdf_filename"] = filename
            _save_history(records)
            return {"status": "success", "record": record}
    raise HTTPException(status_code=404, detail="That history record is no longer available.")


@router.get("/history")
def get_history(request: Request):
    """The logged-in user's latest 5 conversion outputs, newest first."""
    from auth_backend import require_user

    user = require_user(request)
    mine = [r for r in _load_history() if r.get("user_id") == user["id"]]
    return list(reversed(mine))


@router.get("/get-notes")
def get_notes():
    return sorted(p.name for p in PDF_FOLDER.glob("*.pdf"))


@router.get("/pdf/{filename}")
def serve_pdf(filename: str):
    path = (PDF_FOLDER / Path(filename).name).resolve()
    if path.parent != PDF_FOLDER.resolve() or not path.exists():
        raise HTTPException(status_code=404, detail="File not found")
    return FileResponse(path, media_type="application/pdf")
