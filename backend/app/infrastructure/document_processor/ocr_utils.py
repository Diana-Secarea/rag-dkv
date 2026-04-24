"""
Shared OCR utility used by all document processors.

Provides a single entry point for:
  1. Cache lookup (S3 or local disk, keyed by SHA256 of image bytes)
  2. pytesseract OCR  → raw_ocr + confidence score
  3. Optional LLM correction pass  → corrected_ocr
  4. Cache write

Returns a dict:
  {
    "raw_ocr":       str,    # text directly from pytesseract
    "corrected_ocr": str,    # LLM-corrected (same as raw if correction disabled)
    "confidence":    float,  # mean word confidence 0.0–1.0
  }

Used by: DocxProcessor, PdfProcessor, HtmlProcessor, OcrProcessor.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
from pathlib import Path

import structlog

logger = structlog.get_logger(__name__)

_CORRECT_PROMPT = (
    "Fix OCR errors in the text below. "
    "Output only the corrected text, no commentary, no markdown fences.\n\n"
    "OCR text:\n{raw_ocr}"
)


# ── Public entry point ────────────────────────────────────────────────────────

def process_image(image_bytes: bytes, settings) -> dict:
    """
    Run full OCR pipeline on raw image bytes.
    Returns {"raw_ocr", "corrected_ocr", "confidence"}.
    """
    cache_key = hashlib.sha256(image_bytes).hexdigest()

    cached = _cache_get(cache_key, settings)
    if cached:
        logger.debug("ocr_cache_hit", key=cache_key[:8])
        return cached

    raw_ocr, confidence = _run_ocr(image_bytes)

    corrected_ocr = raw_ocr
    if settings.ocr_llm_correct and raw_ocr.strip():
        corrected_ocr = _llm_correct(raw_ocr, settings)

    result = {
        "raw_ocr": raw_ocr,
        "corrected_ocr": corrected_ocr,
        "confidence": confidence,
    }

    _cache_set(cache_key, result, settings)
    return result


# ── OCR ───────────────────────────────────────────────────────────────────────

def _run_ocr(image_bytes: bytes) -> tuple[str, float]:
    import pytesseract
    from PIL import Image

    image = Image.open(io.BytesIO(image_bytes))
    data = pytesseract.image_to_data(image, output_type=pytesseract.Output.DICT)

    confs = [c for c, w in zip(data["conf"], data["text"]) if w.strip() and c >= 0]
    confidence = round(sum(confs) / len(confs) / 100.0, 3) if confs else 0.0
    raw_text = pytesseract.image_to_string(image).strip()

    return raw_text, confidence


def _llm_correct(raw_ocr: str, settings) -> str:
    try:
        from openai import OpenAI
        client = OpenAI(api_key=settings.openai_api_key)
        response = client.chat.completions.create(
            model=settings.openai_enhance_model,
            messages=[{
                "role": "user",
                "content": _CORRECT_PROMPT.format(raw_ocr=raw_ocr),
            }],
            temperature=0.0,
            max_tokens=2048,
        )
        return response.choices[0].message.content.strip()
    except Exception as exc:
        logger.warning("ocr_llm_correction_failed", error=str(exc))
        return raw_ocr


# ── Cache ─────────────────────────────────────────────────────────────────────

def _cache_get(key: str, settings) -> dict | None:
    if settings.ocr_s3_bucket:
        result = _s3_get(key, settings)
        if result is not None:
            return result
    return _local_get(key, settings)


def _cache_set(key: str, data: dict, settings) -> None:
    if settings.ocr_s3_bucket:
        try:
            _s3_set(key, data, settings)
            return
        except Exception as exc:
            logger.warning("ocr_s3_write_failed", error=str(exc))
    _local_set(key, data, settings)


def _local_get(key: str, settings) -> dict | None:
    path = Path(settings.ocr_cache_dir) / f"{key}.json"
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text())
    except Exception:
        return None


def _local_set(key: str, data: dict, settings) -> None:
    cache_dir = Path(settings.ocr_cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / f"{key}.json"
    tmp = path.with_suffix(".tmp")
    try:
        tmp.write_text(json.dumps(data))
        os.replace(tmp, path)
    except Exception as exc:
        logger.warning("ocr_local_cache_write_failed", error=str(exc))
        tmp.unlink(missing_ok=True)


def _s3_get(key: str, settings) -> dict | None:
    import boto3
    from botocore.exceptions import ClientError

    s3 = boto3.client(
        "s3",
        aws_access_key_id=settings.aws_access_key_id or None,
        aws_secret_access_key=settings.aws_secret_access_key or None,
        region_name=settings.aws_region,
    )
    s3_key = f"{settings.ocr_s3_prefix}{key}.json"
    try:
        obj = s3.get_object(Bucket=settings.ocr_s3_bucket, Key=s3_key)
        return json.loads(obj["Body"].read())
    except ClientError as e:
        if e.response["Error"]["Code"] == "NoSuchKey":
            return None
        raise


def _s3_set(key: str, data: dict, settings) -> None:
    import boto3

    s3 = boto3.client(
        "s3",
        aws_access_key_id=settings.aws_access_key_id or None,
        aws_secret_access_key=settings.aws_secret_access_key or None,
        region_name=settings.aws_region,
    )
    s3_key = f"{settings.ocr_s3_prefix}{key}.json"
    s3.put_object(
        Bucket=settings.ocr_s3_bucket,
        Key=s3_key,
        Body=json.dumps(data).encode(),
        ContentType="application/json",
    )
