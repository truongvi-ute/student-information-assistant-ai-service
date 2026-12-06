import time
from pathlib import Path
from typing import Any

import httpx
from fastapi import APIRouter, BackgroundTasks, File, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool

from app.core.config import settings
from app.core.exceptions import DocumentLoadError, IngestionError, VectorDBError
from app.core.logging import logger
from app.db.qdrant import get_qdrant_client
from app.schemas.document import (
    CollectionStatsResponse,
    DeleteDocumentResponse,
    IngestFromStorageRequest,
    IngestFromStorageResponse,
    IngestionResult,
    validate_safe_document_id,
)
from app.services.ingestion.loader import document_loader
from app.services.ingestion.pipeline import ingestion_pipeline

router = APIRouter()

CALLBACK_MAX_ATTEMPTS = 5
CALLBACK_RETRY_BASE_DELAY_SECONDS = 1.0
MAX_UPLOAD_FILE_SIZE_BYTES = 50 * 1024 * 1024  # 50 MiB
UPLOAD_READ_CHUNK_SIZE_BYTES = 1024 * 1024  # 1 MiB


async def _read_upload_bytes_limited(file: UploadFile, max_bytes: int) -> bytes:
    """Đọc UploadFile theo từng chunk để chặn file vượt ngưỡng trước khi tràn RAM."""
    chunks: list[bytes] = []
    total_bytes = 0
    while True:
        read_size = min(UPLOAD_READ_CHUNK_SIZE_BYTES, max_bytes - total_bytes + 1)
        chunk = await file.read(read_size)
        if not chunk:
            break
        total_bytes += len(chunk)
        if total_bytes > max_bytes:
            raise HTTPException(
                status_code=413,
                detail="Kích thước file tải lên không được vượt quá 50 MiB.",
            )
        chunks.append(chunk)
    return b"".join(chunks)


def _resolve_callback_url(payload: IngestFromStorageRequest) -> str:
    if payload.callback_url and payload.callback_url.strip():
        return payload.callback_url.strip()
    base = settings.BACKEND_INTERNAL_URL.rstrip("/")
    return f"{base}/api/internal/documents/{payload.document_id}/rag-status"


def _send_rag_status_callback(callback_url: str, body: dict[str, Any]) -> None:
    if not settings.INTERNAL_API_KEY.strip():
        logger.warning(
            "INTERNAL_API_KEY đang rỗng; callback tới %s có thể bị Backend từ chối (401/403).",
            callback_url,
        )

    for attempt in range(1, CALLBACK_MAX_ATTEMPTS + 1):
        try:
            response = httpx.post(
                callback_url,
                json=body,
                headers={"X-Internal-Api-Key": settings.INTERNAL_API_KEY},
                timeout=10.0,
            )
            response.raise_for_status()
            logger.info("Đã gửi callback trạng thái RAG tới %s: %s", callback_url, body.get("status"))
            return
        except httpx.HTTPStatusError as e:
            status_code = e.response.status_code if e.response is not None else 0
            if 400 <= status_code < 500 and status_code not in {408, 429}:
                logger.error(
                    "Backend từ chối callback trạng thái RAG tới %s (HTTP %d): %s",
                    callback_url,
                    status_code,
                    str(e),
                )
                return
            last_error: Exception = e
        except Exception as e:
            last_error = e

        if attempt < CALLBACK_MAX_ATTEMPTS:
            delay = CALLBACK_RETRY_BASE_DELAY_SECONDS * (2 ** (attempt - 1))
            logger.warning(
                "Gửi callback RAG tới %s thất bại (lần %d/%d): %s. Thử lại sau %.1fs...",
                callback_url,
                attempt,
                CALLBACK_MAX_ATTEMPTS,
                str(last_error),
                delay,
            )
            time.sleep(delay)
        else:
            logger.error(
                "Không thể gửi callback trạng thái RAG tới %s sau %d lần: %s",
                callback_url,
                CALLBACK_MAX_ATTEMPTS,
                str(last_error),
            )


def _run_storage_ingestion_task(
    payload: IngestFromStorageRequest,
    attempt_seq: int | None = None,
) -> None:
    callback_url = _resolve_callback_url(payload)
    logger.info(
        "[Task doc=%s] Bắt đầu nạp nền '%s' (attempt_seq=%s).",
        payload.document_id,
        payload.filename,
        attempt_seq,
    )
    try:
        result = ingestion_pipeline.ingest_from_storage(
            document_id=payload.document_id,
            file_key=payload.file_key,
            filename=payload.filename,
            metadata=payload.metadata,
            attempt_seq=attempt_seq,
        )
        if result.status == "superseded" or (
            attempt_seq is not None
            and not ingestion_pipeline.is_current_attempt(payload.document_id, attempt_seq)
        ):
            logger.info(
                "Bỏ qua callback RAG cho tài liệu '%s' vì phiên nạp cũ đã bị thay thế.",
                payload.document_id,
            )
            return

        if result.status == "success" and result.successful_chunks > 0:
            _send_rag_status_callback(
                callback_url,
                {
                    "status": "READY",
                    "total_chunks": result.successful_chunks,
                    "error_message": None,
                },
            )
        else:
            _send_rag_status_callback(
                callback_url,
                {
                    "status": "FAILED",
                    "total_chunks": 0,
                    "error_message": f"Tài liệu không tạo được dữ liệu vector (status={result.status}).",
                },
            )
    except Exception as e:
        if attempt_seq is not None and not ingestion_pipeline.is_current_attempt(
            payload.document_id, attempt_seq
        ):
            logger.info(
                "Bỏ qua callback FAILED của phiên nạp cũ cho tài liệu '%s': %s",
                payload.document_id,
                str(e),
            )
            return
        logger.error(
            "Lỗi xử lý nền khi nạp tài liệu '%s' (%s): %s",
            payload.document_id,
            payload.filename,
            str(e),
            exc_info=settings.DEBUG,
        )
        _send_rag_status_callback(
            callback_url,
            {
                "status": "FAILED",
                "total_chunks": 0,
                "error_message": str(e),
            },
        )


@router.post("/ingest", response_model=IngestionResult)
async def ingest_document(file: UploadFile = File(...)):
    """Nhận một file tài liệu (.txt, .md, .pdf, .docx) và nạp vào Qdrant Vector DB."""
    filename = Path(file.filename or "").name
    if not filename:
        raise HTTPException(status_code=400, detail="Tên file không hợp lệ.")

    suffix = Path(filename).suffix.lower()
    if suffix not in document_loader.SUPPORTED_EXTENSIONS:
        supported = ", ".join(sorted(document_loader.SUPPORTED_EXTENSIONS))
        raise HTTPException(
            status_code=400,
            detail=f"Định dạng '{suffix}' không được hỗ trợ. Chỉ chấp nhận: {supported}",
        )

    file_bytes = await _read_upload_bytes_limited(file, MAX_UPLOAD_FILE_SIZE_BYTES)
    if not file_bytes:
        raise HTTPException(status_code=400, detail="File tải lên bị rỗng.")

    try:
        return await run_in_threadpool(
            ingestion_pipeline.ingest_bytes,
            file_bytes=file_bytes,
            filename=filename,
        )
    except (DocumentLoadError, IngestionError) as e:
        raise HTTPException(status_code=400, detail=e.message) from e
    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Lỗi khi nạp tài liệu: {str(e)}"
        ) from e


@router.post(
    "/ingest-from-storage",
    status_code=202,
    response_model=IngestFromStorageResponse,
)
async def ingest_document_from_storage(
    payload: IngestFromStorageRequest,
    background_tasks: BackgroundTasks,
):
    """Nhận yêu cầu từ Backend để kéo file từ RustFS/S3 và nạp ngầm vào Qdrant."""
    filename = Path(payload.filename).name
    if not filename:
        raise HTTPException(status_code=400, detail="Tên file không hợp lệ.")

    suffix = Path(filename).suffix.lower()
    if suffix not in document_loader.SUPPORTED_EXTENSIONS:
        supported = ", ".join(sorted(document_loader.SUPPORTED_EXTENSIONS))
        raise HTTPException(
            status_code=400,
            detail=f"Định dạng '{suffix}' không được hỗ trợ. Chỉ chấp nhận: {supported}",
        )

    normalized_payload = payload.model_copy(update={"filename": filename})
    attempt_seq = ingestion_pipeline.register_document_attempt(
        normalized_payload.document_id
    )
    background_tasks.add_task(
        _run_storage_ingestion_task, normalized_payload, attempt_seq
    )

    return IngestFromStorageResponse(
        status="processing",
        document_id=normalized_payload.document_id,
        message="Đã tiếp nhận tài liệu và đang xử lý nạp vào Qdrant trong nền.",
    )


@router.delete("/{document_id}", response_model=DeleteDocumentResponse)
def delete_document_vectors(document_id: str):
    """Xóa toàn bộ vector của tài liệu khỏi Qdrant khi tài liệu bị lưu trữ (ARCHIVED)."""
    try:
        cleaned_id = validate_safe_document_id(document_id)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e

    try:
        ingestion_pipeline.delete_document(cleaned_id)
        return DeleteDocumentResponse(
            status="deleted",
            document_id=cleaned_id,
            message="Đã xóa dữ liệu vector của tài liệu khỏi Qdrant.",
        )
    except IngestionError as e:
        raise HTTPException(status_code=400, detail=e.message) from e
    except VectorDBError as e:
        raise HTTPException(status_code=502, detail=e.message) from e
    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Lỗi khi xóa vector tài liệu: {str(e)}"
        ) from e


@router.get("/collection-stats", response_model=CollectionStatsResponse)
def get_collection_stats():
    """Xem số lượng vector points và thông số collection hiện tại trên Qdrant."""
    try:
        client = get_qdrant_client()
        info = client.get_collection(settings.QDRANT_COLLECTION)
        return CollectionStatsResponse(
            collection_name=settings.QDRANT_COLLECTION,
            points_count=info.points_count or 0,
            vector_size=settings.QDRANT_VECTOR_SIZE,
            status=info.status.value if info.status else "unknown",
        )
    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Lỗi truy vấn Qdrant: {str(e)}"
        ) from e
