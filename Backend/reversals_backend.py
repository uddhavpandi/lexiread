"""Error Detection / Correction routes (learning support, not diagnosis).

Upload a photo of handwriting -> the learner sees:
  1. what they wrote (original text),
  2. the corrected text in an easy-reading view,
  3. a gentle list of the mistakes with corrections.

Handwriting is read by the fully local ONNX vision pipeline
(handwriting_local.py: DBNet detection -> fast CTC recogniser -> TrOCR
fallback, hash-cached). Every result is then checked by the local language
pipeline (language_checker.py): spelling/common misspellings
(correction_model.py) -> grammar/syntax rules + local T5 grammar model
(grammar_model.py) -> semantic similarity guard/score (semantic_model.py).
No API key or network access is needed at runtime.
"""
import asyncio
import logging

from dotenv import load_dotenv
from fastapi import APIRouter, File, HTTPException, UploadFile

from language_checker import check_text

load_dotenv()

router = APIRouter(prefix="/reversals", tags=["Error Detection"])
logger = logging.getLogger(__name__)


@router.post("/detect-errors")
async def detect_errors(file: UploadFile = File(...)):
    img_bytes = await file.read()
    if not img_bytes:
        raise HTTPException(status_code=400, detail="Empty image file.")
    if file.content_type and not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Please upload an image of your handwriting.")

    from handwriting_local import HandwritingUnavailable, recognize_page

    try:
        result = await asyncio.to_thread(recognize_page, img_bytes)
    except HandwritingUnavailable as e:
        raise HTTPException(status_code=503, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.exception("Local handwriting error detection failed")
        raise HTTPException(status_code=500, detail=f"Handwriting check failed: {e}")

    original = str(result.get("text", "")).strip()
    if not original:
        raise HTTPException(
            status_code=400,
            detail="No writing detected in this image. Try a clearer photo.",
        )

    check = await asyncio.to_thread(check_text, original)
    corrected = check["corrected_text"]
    mistakes = check["mistakes"]
    return {
        "status": "success",
        "original_text": original,
        "corrected_text": corrected,
        "mistakes": [
            {
                "found": str(m.get("found", "")),
                "corrected": str(m.get("corrected", "")),
                "explanation": str(m.get("explanation", "Spelling mistake.")),
                "type": str(m.get("type", "spelling")),
                "category": str(m.get("category", "")),
            }
            for m in mistakes
        ],
        "lines": result.get("lines", []),
        "ocr_meta": result.get("meta", {}),
        "language_meta": check.get("meta", {}),
    }
