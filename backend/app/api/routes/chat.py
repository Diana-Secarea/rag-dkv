"""
Chat API routes.

POST /api/v1/chat/stream
  Accept a chat request and return a streaming SSE response.
  The stream emits: token | sources | metrics | error | done events.

POST /api/v1/documents/upload  (bonus)
  Upload a document file for immediate ingestion.
"""
from __future__ import annotations

import io
import tempfile
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, Request, UploadFile
from fastapi.responses import StreamingResponse

from app.core.logging import get_logger
from app.domain.exceptions import AppError
from app.domain.models import ChatRequest
from app.infrastructure.document_processor.factory import supported_extensions
from app.services.chat_service import ChatService
from app.services.kg_pipeline.ingestion_service import IngestionService

logger = get_logger(__name__)
router = APIRouter(prefix="/api/v1", tags=["chat"])


def _get_chat_service(request: Request) -> ChatService:
    return request.app.state.chat_service


def _get_ingestion_service(request: Request) -> IngestionService:
    return request.app.state.ingestion_service


@router.post("/chat/stream")
async def chat_stream(
    request: Request,
    body: ChatRequest,
    chat_service: ChatService = Depends(_get_chat_service),
) -> StreamingResponse:
    """
    Stream a chat response as Server-Sent Events.

    The client reads the response body as a stream.  Each line beginning
    with `data:` contains a JSON payload with a `type` discriminator.

    Event types:
      token   — partial response text
      sources — list of retrieved document references (emitted once, after tokens)
      metrics — latency breakdown (ms)
      error   — error message (stream ends after this)
      done    — signals stream completion (always last)
    """
    # Enforce: user can only query their own data or the shared corpus
    auth_user = request.state.user_id
    if body.user_id not in ("shared", auth_user):
        raise HTTPException(status_code=403, detail="Cannot access another user's data")

    return StreamingResponse(
        chat_service.stream(body),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",   # disable nginx buffering for SSE
            "Connection": "keep-alive",
        },
    )


@router.post("/documents/upload")
async def upload_document(
    file: UploadFile,
    request: Request,
    ingestion_service: IngestionService = Depends(_get_ingestion_service),
) -> dict:
    """
    Upload and immediately ingest a document.

    Accepts: PDF, DOCX, HTML.
    Returns ingestion summary with chunk count.
    """
    ext = Path(file.filename or "").suffix.lower()
    if ext not in supported_extensions():
        raise HTTPException(
            status_code=415,
            detail=f"Unsupported file type '{ext}'. Supported: {supported_extensions()}",
        )

    # Write to a temp file so processors can open it by path
    with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as tmp:
        content = await file.read()
        tmp.write(content)
        tmp_path = Path(tmp.name)

    named_path: Path | None = None
    try:
        # Rename so metadata shows the real filename
        named_path = tmp_path.with_name(file.filename or tmp_path.name)
        tmp_path.rename(named_path)
        result = await ingestion_service.ingest_file(named_path, user_id=request.state.user_id)
    except AppError as exc:
        raise HTTPException(status_code=422, detail=exc.detail) from exc
    finally:
        # Best-effort cleanup of temp files
        for p in filter(None, [named_path, tmp_path]):
            try:
                p.unlink(missing_ok=True)
            except Exception:
                pass

    return result
