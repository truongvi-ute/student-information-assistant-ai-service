import inspect
import io
import json
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import MagicMock, patch

import docx
import httpx
import pytest
from fastapi.testclient import TestClient
from qdrant_client.http.models import PayloadSchemaType

from app.api.v1.routers import chat as chat_router
from app.api.v1.routers import documents as documents_router
from app.api.v1.routers.documents import _run_storage_ingestion_task
from app.core.config import settings
from app.core.exceptions import IngestionError, VectorDBError
from app.db.qdrant import init_collection
from app.main import app
from app.schemas.document import Chunk, IngestFromStorageRequest, IngestionResult
from app.services.embedding import EmbeddingService
from app.services.ingestion.chunker import TextChunker
from app.services.ingestion.pipeline import IngestionPipeline
from scripts.ingest import load_manifest_metadata


def _create_docx_bytes(text: str) -> bytes:
    document = docx.Document()
    document.add_heading("Thông báo học vụ", level=1)
    document.add_paragraph(text)
    buf = io.BytesIO()
    document.save(buf)
    return buf.getvalue()


def test_idempotent_point_id():
    """Đảm bảo cùng 1 file và chunk index sẽ luôn sinh cùng Point ID."""
    source = "G:/docs/quy_che.pdf"
    id_1 = IngestionPipeline.generate_point_id(source, chunk_index=0)
    id_2 = IngestionPipeline.generate_point_id(source, chunk_index=0)
    id_diff = IngestionPipeline.generate_point_id(source, chunk_index=1)

    assert id_1 == id_2
    assert id_1 != id_diff


def test_pipeline_with_empty_and_corrupt_files():
    """Kiểm tra pipeline xử lý an toàn khi gặp file rỗng."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        empty_file = tmp_path / "empty.txt"
        empty_file.write_text("", encoding="utf-8")

        mock_embedding = MagicMock()
        mock_embedding.embed_texts.return_value = []

        test_pipeline = IngestionPipeline(embed_service=mock_embedding)

        with patch("app.services.ingestion.pipeline.init_collection"):
            result = test_pipeline.ingest_path(empty_file)

        assert result.status == "empty"
        assert result.successful_chunks == 0


def test_pipeline_ingest_bytes_docx_preserves_filename_and_metadata():
    """Kiểm tra ingest_bytes với file .docx lưu đúng filename và metadata vào Qdrant payload."""
    docx_bytes = _create_docx_bytes(
        "Sinh viên đăng ký tối thiểu 14 tín chỉ mỗi học kỳ."
    )

    mock_embedding = MagicMock()
    mock_embedding.embed_texts.return_value = [[0.1] * 768]

    mock_qdrant = MagicMock()
    with patch(
        "app.services.ingestion.pipeline.get_qdrant_client", return_value=mock_qdrant
    ):
        test_pipeline = IngestionPipeline(embed_service=mock_embedding)

    with patch("app.services.ingestion.pipeline.init_collection"):
        result = test_pipeline.ingest_bytes(
            file_bytes=docx_bytes,
            filename="quy_che_2025.docx",
            metadata={"document_id": "doc-123", "faculty": "CNTT"},
        )

    assert result.status == "success"
    assert result.successful_chunks == 1

    upserted_points = mock_qdrant.upsert.call_args.kwargs["points"]
    payload = upserted_points[0].payload
    assert payload["filename"] == "quy_che_2025.docx"
    assert payload["extension"] == ".docx"
    assert payload["document_id"] == "doc-123"
    assert payload["faculty"] == "CNTT"
    assert "# Thông báo học vụ" in payload["content"]


def test_upload_endpoint_accepts_docx(monkeypatch):
    """Kiểm tra POST /v1/documents/ingest nhận .docx, chạy threadpool và chặn file vượt 20 MiB (HTTP 413)."""
    assert documents_router.MAX_UPLOAD_FILE_SIZE_BYTES == 20 * 1024 * 1024
    docx_bytes = _create_docx_bytes("Nội dung thử nghiệm upload DOCX.")
    client = TestClient(app)

    with patch(
        "app.api.v1.routers.documents.ingestion_pipeline.ingest_bytes"
    ) as mock_ingest:
        mock_ingest.return_value = IngestionResult(
            total_files=1,
            total_chunks=1,
            successful_chunks=1,
            failed_files=[],
            status="success",
        )
        res = client.post(
            "/v1/documents/ingest",
            files={
                "file": (
                    "huong_dan.docx",
                    docx_bytes,
                    "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                )
            },
        )

    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "success"
    assert body["successful_chunks"] == 1
    mock_ingest.assert_called_once_with(
        file_bytes=docx_bytes,
        filename="huong_dan.docx",
    )

    monkeypatch.setattr(documents_router, "MAX_UPLOAD_FILE_SIZE_BYTES", 16)
    monkeypatch.setattr(documents_router, "UPLOAD_READ_CHUNK_SIZE_BYTES", 8)
    with patch(
        "app.api.v1.routers.documents.ingestion_pipeline.ingest_bytes"
    ) as mock_ingest_limit:
        mock_ingest_limit.return_value = IngestionResult(
            total_files=1,
            total_chunks=1,
            successful_chunks=1,
            failed_files=[],
            status="success",
        )
        res_exact = client.post(
            "/v1/documents/ingest",
            files={"file": ("exact.txt", b"a" * 16, "text/plain")},
        )
        assert res_exact.status_code == 200
        mock_ingest_limit.assert_called_once_with(
            file_bytes=b"a" * 16,
            filename="exact.txt",
        )

        mock_ingest_limit.reset_mock()
        res_oversize = client.post(
            "/v1/documents/ingest",
            files={"file": ("oversize.txt", b"a" * 17, "text/plain")},
        )
        assert res_oversize.status_code == 413
        assert "20 MiB" in res_oversize.json()["detail"]
        mock_ingest_limit.assert_not_called()


def test_sync_io_routes_are_not_async_coroutines():
    """Các route I/O đồng bộ phải dùng def thường để FastAPI tự đẩy vào threadpool."""
    assert not inspect.iscoroutinefunction(chat_router.search_documents)
    assert not inspect.iscoroutinefunction(chat_router.chat_with_rag)
    assert not inspect.iscoroutinefunction(documents_router.get_collection_stats)
    assert not inspect.iscoroutinefunction(documents_router.delete_document_vectors)


def test_pipeline_ingest_from_storage_uploads_markdown_and_deletes_old_points():
    """Kiểm tra ingest_from_storage tải file từ RustFS, xóa point cũ, upsert payload kèm offset và lưu extracted markdown."""
    docx_bytes = _create_docx_bytes("Sinh viên nộp học phí đúng hạn quy định.")

    mock_storage = MagicMock()
    mock_storage.download_file.return_value = docx_bytes

    mock_embedding = MagicMock()
    mock_embedding.embed_texts.return_value = [[0.2] * 768]

    mock_qdrant = MagicMock()
    with patch(
        "app.services.ingestion.pipeline.get_qdrant_client", return_value=mock_qdrant
    ):
        test_pipeline = IngestionPipeline(
            embed_service=mock_embedding,
            storage=mock_storage,
        )

    with patch("app.services.ingestion.pipeline.init_collection"):
        result = test_pipeline.ingest_from_storage(
            document_id="doc-99",
            file_key="documents/doc-99.docx",
            filename="hoc_phi.docx",
            metadata={"title": "Quy định học phí"},
        )

    assert result.status == "success"
    assert result.successful_chunks == 1
    mock_storage.download_file.assert_called_once_with("documents/doc-99.docx")
    mock_qdrant.delete.assert_called_once()

    upserted_points = mock_qdrant.upsert.call_args.kwargs["points"]
    payload = upserted_points[0].payload
    assert payload["document_id"] == "doc-99"
    assert payload["storage_path"] == "documents/doc-99.docx"
    assert payload["filename"] == "hoc_phi.docx"
    assert payload["char_start"] == 0
    assert payload["char_end"] > 0

    mock_storage.upload_text.assert_called_once()
    uploaded_key, uploaded_markdown = mock_storage.upload_text.call_args.args
    assert uploaded_key == "extracted/doc-99.md"
    assert "# Thông báo học vụ" in uploaded_markdown


def test_ingest_from_storage_endpoint_validates_and_accepts():
    """Kiểm tra endpoint POST /v1/documents/ingest-from-storage trả 400 nếu đuôi file sai và 202 nếu hợp lệ."""
    client = TestClient(app)

    bad_res = client.post(
        "/v1/documents/ingest-from-storage",
        json={
            "document_id": "doc-1",
            "file_key": "documents/doc-1.exe",
            "filename": "virus.exe",
        },
    )
    assert bad_res.status_code == 400

    with patch("app.api.v1.routers.documents._run_storage_ingestion_task") as mock_task:
        ok_res = client.post(
            "/v1/documents/ingest-from-storage",
            json={
                "document_id": "doc-2",
                "file_key": "documents/doc-2.pdf",
                "filename": "quy_che.pdf",
            },
        )

    assert ok_res.status_code == 202
    assert ok_res.json()["status"] == "processing"
    assert ok_res.json()["document_id"] == "doc-2"
    mock_task.assert_called_once()


def test_run_storage_ingestion_task_sends_ready_and_failed_callbacks():
    """Kiểm tra background task gửi callback READY hoặc FAILED kèm X-Internal-Api-Key."""
    payload = IngestFromStorageRequest(
        document_id="doc-3",
        file_key="documents/doc-3.pdf",
        filename="quy_che.pdf",
        callback_url="http://localhost:8080/api/internal/documents/doc-3/rag-status",
    )

    with (
        patch(
            "app.api.v1.routers.documents.ingestion_pipeline.ingest_from_storage",
            return_value=IngestionResult(
                total_files=1,
                total_chunks=4,
                successful_chunks=4,
                failed_files=[],
                status="success",
            ),
        ),
        patch("app.api.v1.routers.documents.httpx.post") as mock_post,
    ):
        mock_post.return_value = MagicMock()
        _run_storage_ingestion_task(payload)

    assert mock_post.call_count == 1
    assert mock_post.call_args.kwargs["json"]["status"] == "READY"
    assert mock_post.call_args.kwargs["json"]["total_chunks"] == 4
    assert "X-Internal-Api-Key" in mock_post.call_args.kwargs["headers"]

    with (
        patch(
            "app.api.v1.routers.documents.ingestion_pipeline.ingest_from_storage",
            side_effect=RuntimeError("RustFS timeout"),
        ),
        patch("app.api.v1.routers.documents.httpx.post") as mock_post_err,
    ):
        mock_post_err.return_value = MagicMock()
        _run_storage_ingestion_task(payload)

    assert mock_post_err.call_count == 1
    assert mock_post_err.call_args.kwargs["json"]["status"] == "FAILED"
    assert "RustFS timeout" in mock_post_err.call_args.kwargs["json"]["error_message"]


def test_pipeline_prepends_title_and_description_only_to_embedding_text():
    """Kiểm tra embed_texts nhận tiền tố [Tài liệu | Mô tả] nhưng Qdrant payload giữ nguyên content gốc."""
    docx_bytes = _create_docx_bytes("Sinh viên học mật mã ứng dụng.")

    mock_embedding = MagicMock()
    mock_embedding.embed_texts.return_value = [[0.3] * 768]

    mock_qdrant = MagicMock()
    with patch(
        "app.services.ingestion.pipeline.get_qdrant_client", return_value=mock_qdrant
    ):
        test_pipeline = IngestionPipeline(embed_service=mock_embedding)

    with patch("app.services.ingestion.pipeline.init_collection"):
        result = test_pipeline.ingest_bytes(
            file_bytes=docx_bytes,
            filename="53f866dc-442b-4b57-a958-aa88430811eb_QD-CTDT-ATTT.docx",
            metadata={
                "title": "Chương trình đào tạo ngành An toàn thông tin (2026)",
                "description": "Ngành An toàn thông tin (ATTT), mã 7480202",
            },
        )

    assert result.status == "success"
    embedded_texts = mock_embedding.embed_texts.call_args.args[0]
    assert len(embedded_texts) == 1
    assert embedded_texts[0].startswith(
        "[Tài liệu: Chương trình đào tạo ngành An toàn thông tin (2026) | Mô tả: Ngành An toàn thông tin (ATTT), mã 7480202]\n"
    )
    assert "Sinh viên học mật mã ứng dụng." in embedded_texts[0]

    upserted_points = mock_qdrant.upsert.call_args.kwargs["points"]
    payload_content = upserted_points[0].payload["content"]
    assert not payload_content.startswith("[Tài liệu:")
    assert "Mô tả:" not in payload_content
    assert payload_content.startswith("# Thông báo học vụ")


def test_build_embedding_text_truncates_to_100_chars_and_strips_uuid_filename():
    """Kiểm tra cắt gọn tối đa 100 ký tự/phần và bỏ tiền tố UUID khi fallback về filename."""
    long_title = "T" * 120
    long_desc = "D" * 130
    chunk_with_long_meta = Chunk(
        content="Nội dung bảng môn học.",
        chunk_index=0,
        metadata={"title": long_title, "description": long_desc},
    )

    embedded_long = IngestionPipeline._build_embedding_text(chunk_with_long_meta)
    expected_prefix = f"[Tài liệu: {'T' * 100} | Mô tả: {'D' * 100}]\n"
    assert embedded_long == f"{expected_prefix}Nội dung bảng môn học."

    chunk_fallback = Chunk(
        content="Bảng điều kiện tốt nghiệp.",
        chunk_index=1,
        metadata={
            "title": "   ",
            "filename": "53f866dc-442b-4b57-a958-aa88430811eb_QD-BanhanhCTDT-Kythuatdulieu-2026.pdf",
        },
    )
    embedded_fallback = IngestionPipeline._build_embedding_text(chunk_fallback)
    assert (
        embedded_fallback
        == "[Tài liệu: QD-BanhanhCTDT-Kythuatdulieu-2026.pdf]\nBảng điều kiện tốt nghiệp."
    )


def test_init_collection_creates_document_id_payload_index():
    """Kiểm tra init_collection luôn tạo payload index KEYWORD cho trường document_id."""
    mock_client = MagicMock()
    mock_client.collection_exists.return_value = False

    init_collection(mock_client)

    mock_client.create_collection.assert_called_once()
    mock_client.create_payload_index.assert_called_once_with(
        collection_name=settings.QDRANT_COLLECTION,
        field_name="document_id",
        field_schema=PayloadSchemaType.KEYWORD,
    )


def test_pipeline_delete_document_removes_vectors_and_markdown_idempotently():
    """Kiểm tra delete_document xóa vector Qdrant, dọn best-effort Markdown và xử lý idempotent/lỗi."""
    mock_qdrant = MagicMock()
    mock_qdrant.collection_exists.return_value = True
    mock_storage = MagicMock()

    with patch("app.services.ingestion.pipeline.get_qdrant_client", return_value=mock_qdrant):
        pipeline = IngestionPipeline(embed_service=MagicMock(), storage=mock_storage)

    pipeline.delete_document("  doc-archive-1  ")
    mock_qdrant.delete.assert_called_once()
    assert mock_qdrant.delete.call_args.kwargs["wait"] is True
    mock_storage.delete_file.assert_called_once_with("extracted/doc-archive-1.md")

    # Collection chưa tồn tại -> idempotent no-op cho Qdrant, vẫn dọn best-effort Storage
    mock_qdrant.reset_mock()
    mock_storage.reset_mock()
    mock_qdrant.collection_exists.return_value = False
    mock_storage.delete_file.side_effect = RuntimeError("RustFS busy")

    pipeline.delete_document("doc-missing")
    mock_qdrant.delete.assert_not_called()
    mock_storage.delete_file.assert_called_once_with("extracted/doc-missing.md")

    # Lỗi Qdrant -> ném VectorDBError
    mock_qdrant.collection_exists.return_value = True
    mock_qdrant.delete.side_effect = RuntimeError("Qdrant down")
    with pytest.raises(VectorDBError):
        pipeline.delete_document("doc-err")


def test_delete_document_endpoint_returns_deleted_and_handles_errors():
    """Kiểm tra DELETE /v1/documents/{document_id} trả 200, 400 nếu rỗng và 502 khi lỗi Qdrant."""
    client = TestClient(app)

    with patch("app.api.v1.routers.documents.ingestion_pipeline.delete_document") as mock_del:
        res_ok = client.delete("/v1/documents/doc-archive-1")

    assert res_ok.status_code == 200
    assert res_ok.json()["status"] == "deleted"
    assert res_ok.json()["document_id"] == "doc-archive-1"
    mock_del.assert_called_once_with("doc-archive-1")

    res_blank = client.delete("/v1/documents/%20%20")
    assert res_blank.status_code == 400

    with patch(
        "app.api.v1.routers.documents.ingestion_pipeline.delete_document",
        side_effect=VectorDBError("Qdrant unreachable"),
    ):
        res_err = client.delete("/v1/documents/doc-err")

    assert res_err.status_code == 502


def test_pipeline_uploads_markdown_before_qdrant_upsert_and_skips_upsert_on_storage_failure():
    """Kiểm tra lưu Markdown lên RustFS trước khi xóa/upsert Qdrant để tránh vector mồ côi."""
    docx_bytes = _create_docx_bytes("Quy định chuẩn đầu ra ngoại ngữ.")
    events: list[str] = []

    mock_storage = MagicMock()
    mock_storage.download_file.return_value = docx_bytes
    mock_storage.upload_text.side_effect = lambda *_args, **_kwargs: events.append("upload_text")

    mock_embedding = MagicMock()
    mock_embedding.embed_texts.return_value = [[0.4] * 768]

    mock_qdrant = MagicMock()
    mock_qdrant.delete.side_effect = lambda **_kwargs: events.append("qdrant_delete")
    mock_qdrant.upsert.side_effect = lambda **_kwargs: events.append("qdrant_upsert")

    with patch("app.services.ingestion.pipeline.get_qdrant_client", return_value=mock_qdrant):
        pipeline = IngestionPipeline(embed_service=mock_embedding, storage=mock_storage)

    with patch("app.services.ingestion.pipeline.init_collection"):
        result = pipeline.ingest_from_storage(
            document_id="doc-order",
            file_key="documents/doc-order.docx",
            filename="order.docx",
        )

    assert result.status == "success"
    assert events == ["upload_text", "qdrant_delete", "qdrant_upsert"]

    mock_storage_err = MagicMock()
    mock_storage_err.download_file.return_value = docx_bytes
    mock_storage_err.upload_text.side_effect = RuntimeError("RustFS upload failed")
    mock_qdrant_err = MagicMock()

    with patch("app.services.ingestion.pipeline.get_qdrant_client", return_value=mock_qdrant_err):
        err_pipeline = IngestionPipeline(embed_service=mock_embedding, storage=mock_storage_err)

    with (
        patch("app.services.ingestion.pipeline.init_collection"),
        pytest.raises(RuntimeError, match="RustFS upload failed"),
    ):
        err_pipeline.ingest_from_storage(
            document_id="doc-fail",
            file_key="documents/doc-fail.docx",
            filename="fail.docx",
        )

    mock_qdrant_err.delete.assert_not_called()
    mock_qdrant_err.upsert.assert_not_called()


def test_pipeline_ingest_from_storage_cleans_old_points_when_empty():
    """Khi retry nạp lại từ Storage nhưng tài liệu rỗng, phải dọn sạch points cũ của document_id."""
    mock_storage = MagicMock()
    mock_storage.download_file.return_value = b""

    mock_embedding = MagicMock()
    mock_qdrant = MagicMock()
    mock_qdrant.collection_exists.return_value = True

    with patch("app.services.ingestion.pipeline.get_qdrant_client", return_value=mock_qdrant):
        pipeline = IngestionPipeline(embed_service=mock_embedding, storage=mock_storage)

    with patch("app.services.ingestion.pipeline.init_collection"):
        result = pipeline.ingest_from_storage(
            document_id="doc-empty",
            file_key="documents/doc-empty.txt",
            filename="empty.txt",
        )

    assert result.status == "empty"
    assert result.successful_chunks == 0
    mock_qdrant.delete.assert_called_once()
    mock_storage.delete_file.assert_called_once_with("extracted/doc-empty.md")
    mock_qdrant.upsert.assert_not_called()


def test_run_storage_ingestion_task_preserves_attempt_id_and_retries_transient_callback_error():
    """Kiểm tra callback giữ nguyên ?attemptId=..., retry lỗi tạm thời và không retry lỗi 4xx."""
    callback_url = "http://localhost:8080/api/internal/documents/doc-retry/rag-status?attemptId=attempt-123"
    payload = IngestFromStorageRequest(
        document_id="doc-retry",
        file_key="documents/doc-retry.pdf",
        filename="quy_che.pdf",
        callback_url=callback_url,
    )
    req = httpx.Request("POST", callback_url)
    resp_503 = httpx.Response(503, request=req)
    resp_401 = httpx.Response(401, request=req)

    with (
        patch(
            "app.api.v1.routers.documents.ingestion_pipeline.ingest_from_storage",
            return_value=IngestionResult(
                total_files=1,
                total_chunks=2,
                successful_chunks=2,
                failed_files=[],
                status="success",
            ),
        ),
        patch(
            "app.api.v1.routers.documents.httpx.post",
            side_effect=[
                httpx.ConnectError("Connection reset", request=req),
                httpx.HTTPStatusError("503", request=req, response=resp_503),
                MagicMock(),
            ],
        ) as mock_post,
        patch("app.api.v1.routers.documents.time.sleep") as mock_sleep,
    ):
        _run_storage_ingestion_task(payload)

    assert mock_post.call_count == 3
    assert mock_sleep.call_count == 2
    assert mock_post.call_args.args[0] == callback_url
    assert mock_post.call_args.kwargs["json"]["status"] == "READY"

    with (
        patch(
            "app.api.v1.routers.documents.ingestion_pipeline.ingest_from_storage",
            return_value=IngestionResult(
                total_files=1,
                total_chunks=2,
                successful_chunks=2,
                failed_files=[],
                status="success",
            ),
        ),
        patch(
            "app.api.v1.routers.documents.httpx.post",
            side_effect=httpx.HTTPStatusError("401", request=req, response=resp_401),
        ) as mock_post_401,
        patch("app.api.v1.routers.documents.time.sleep") as mock_sleep_401,
    ):
        _run_storage_ingestion_task(payload)

    assert mock_post_401.call_count == 1
    mock_sleep_401.assert_not_called()

    resp_429 = httpx.Response(429, request=req)
    with (
        patch(
            "app.api.v1.routers.documents.ingestion_pipeline.ingest_from_storage",
            return_value=IngestionResult(
                total_files=1,
                total_chunks=1,
                successful_chunks=1,
                failed_files=[],
                status="success",
            ),
        ),
        patch(
            "app.api.v1.routers.documents.httpx.post",
            side_effect=[
                httpx.HTTPStatusError("429", request=req, response=resp_429),
                MagicMock(),
            ],
        ) as mock_post_429,
        patch("app.api.v1.routers.documents.time.sleep") as mock_sleep_429,
    ):
        _run_storage_ingestion_task(payload)

    assert mock_post_429.call_count == 2
    mock_sleep_429.assert_called_once()


def test_document_id_validation_blocks_path_traversal_across_endpoints_and_pipeline():
    """Chặn document_id chứa ký tự path traversal (.., /, \\) ở cả schema, router và pipeline."""
    client = TestClient(app)

    bad_ingest = client.post(
        "/v1/documents/ingest-from-storage",
        json={
            "document_id": "../other-bucket/secret",
            "file_key": "documents/doc.pdf",
            "filename": "doc.pdf",
        },
    )
    assert bad_ingest.status_code == 422

    for unsafe_id in ("..%5Csecret", "foo..bar", ".hidden", "doc."):
        res_del = client.delete(f"/v1/documents/{unsafe_id}")
        assert res_del.status_code == 400

    mock_qdrant = MagicMock()
    mock_storage = MagicMock()
    with patch("app.services.ingestion.pipeline.get_qdrant_client", return_value=mock_qdrant):
        pipeline = IngestionPipeline(embed_service=MagicMock(), storage=mock_storage)

    for unsafe_raw in ("../secret", "folder/doc", "folder\\doc", "..", "   "):
        with pytest.raises(IngestionError):
            pipeline.delete_document(unsafe_raw)
        with pytest.raises(IngestionError):
            pipeline.ingest_from_storage(
                document_id=unsafe_raw,
                file_key="documents/doc.pdf",
                filename="doc.pdf",
            )


def test_pipeline_rolls_back_qdrant_and_extracted_markdown_on_upsert_failure():
    """Nếu upsert Qdrant lỗi giữa chừng, phải dọn cả points dở dang lẫn file Markdown vừa upload."""
    docx_bytes = _create_docx_bytes("Nội dung kiểm thử rollback khi Qdrant lỗi.")
    mock_storage = MagicMock()
    mock_storage.download_file.return_value = docx_bytes

    mock_chunker = MagicMock()
    mock_chunker.split_documents.return_value = [
        Chunk(
            content=f"Đoạn {idx}",
            chunk_index=idx,
            metadata={"document_id": "doc-rb", "filename": "rb.docx"},
        )
        for idx in range(120)
    ]
    mock_embedding = MagicMock()
    mock_embedding.embed_texts.return_value = [[0.1] * 768 for _ in range(120)]

    mock_qdrant = MagicMock()
    mock_qdrant.upsert.side_effect = [None, RuntimeError("Qdrant batch 2 failed")]

    with patch("app.services.ingestion.pipeline.get_qdrant_client", return_value=mock_qdrant):
        pipeline = IngestionPipeline(
            chunker=mock_chunker,
            embed_service=mock_embedding,
            storage=mock_storage,
        )

    with (
        patch("app.services.ingestion.pipeline.init_collection"),
        pytest.raises(RuntimeError, match="Qdrant batch 2 failed"),
    ):
        pipeline.ingest_from_storage(
            document_id="doc-rb",
            file_key="documents/doc-rb.docx",
            filename="rb.docx",
        )

    mock_storage.upload_text.assert_called_once()
    # Xóa 1 lần trước khi upsert + 1 lần rollback khi batch 2 thất bại
    assert mock_qdrant.delete.call_count == 2
    mock_storage.delete_file.assert_called_once_with("extracted/doc-rb.md")


def test_superseded_ingestion_attempt_aborts_before_writing_and_skips_callback():
    """Phiên nạp cũ bị thay thế bởi retry hoặc delete_document không được ghi Qdrant/Storage hay gửi callback."""
    docx_bytes = _create_docx_bytes("Nội dung của phiên nạp cũ.")
    mock_storage = MagicMock()
    mock_storage.download_file.return_value = docx_bytes
    mock_qdrant = MagicMock()
    mock_qdrant.collection_exists.return_value = True
    mock_embedding = MagicMock()

    with patch("app.services.ingestion.pipeline.get_qdrant_client", return_value=mock_qdrant):
        pipeline = IngestionPipeline(embed_service=mock_embedding, storage=mock_storage)

    seq1 = pipeline.register_document_attempt("doc-race")

    def _embed_while_superseded(_texts: list[str], **_kwargs) -> list[list[float]]:
        # Giả lập có yêu cầu retry mới đến trong lúc luồng cũ đang chờ tạo embedding
        pipeline.register_document_attempt("doc-race")
        return [[0.2] * 768]

    mock_embedding.embed_texts.side_effect = _embed_while_superseded

    with patch("app.services.ingestion.pipeline.init_collection"):
        result = pipeline.ingest_from_storage(
            document_id="doc-race",
            file_key="documents/doc-race.docx",
            filename="race.docx",
            attempt_seq=seq1,
        )

    assert result.status == "superseded"
    assert result.successful_chunks == 0
    mock_storage.upload_text.assert_not_called()
    mock_qdrant.delete.assert_not_called()
    mock_qdrant.upsert.assert_not_called()
    mock_storage.delete_file.assert_not_called()

    # Trường hợp tài liệu bị ARCHIVED (delete_document) trước khi background task cũ kịp chạy
    mock_storage.reset_mock()
    mock_qdrant.reset_mock()
    seq_before_archive = pipeline.register_document_attempt("doc-archived")
    pipeline.delete_document("doc-archived")
    mock_storage.reset_mock()
    mock_qdrant.reset_mock()

    payload = IngestFromStorageRequest(
        document_id="doc-archived",
        file_key="documents/doc-archived.docx",
        filename="archived.docx",
        callback_url="http://localhost:8080/api/internal/documents/doc-archived/rag-status?attemptId=old",
    )
    with (
        patch("app.api.v1.routers.documents.ingestion_pipeline", pipeline),
        patch("app.api.v1.routers.documents.httpx.post") as mock_post,
    ):
        _run_storage_ingestion_task(payload, attempt_seq=seq_before_archive)

    mock_storage.download_file.assert_not_called()
    mock_qdrant.upsert.assert_not_called()
    mock_post.assert_not_called()


def test_pipeline_aborts_between_embedding_batches_when_superseded(monkeypatch):
    """Nếu có retry/delete mới xuất hiện sau batch đầu, phải dừng ngay trước batch tiếp theo."""
    monkeypatch.setattr(settings, "EMBEDDING_BATCH_SIZE", 2)
    text_content = "\n\n".join(
        f"Đoạn văn bản quy chế học vụ số {i:02d} khá dài." for i in range(5)
    )
    mock_storage = MagicMock()
    mock_storage.download_file.return_value = text_content.encode("utf-8")
    mock_qdrant = MagicMock()
    mock_qdrant.collection_exists.return_value = True
    embed_service = EmbeddingService(rpm_limit=0)

    with patch("app.services.ingestion.pipeline.get_qdrant_client", return_value=mock_qdrant):
        pipeline = IngestionPipeline(
            chunker=TextChunker(chunk_size=60, chunk_overlap=10),
            embed_service=embed_service,
            storage=mock_storage,
        )

    seq1 = pipeline.register_document_attempt("doc-abort-mid")
    mock_vector = [0.2] * settings.QDRANT_VECTOR_SIZE

    def _fake_embed(**kwargs):
        pipeline.register_document_attempt("doc-abort-mid")
        return {"embedding": [mock_vector] * len(kwargs["content"])}

    with (
        patch("app.services.ingestion.pipeline.init_collection"),
        patch("app.services.embedding.genai.configure"),
        patch("app.services.embedding.genai.embed_content", side_effect=_fake_embed) as mock_embed,
    ):
        result = pipeline.ingest_from_storage(
            document_id="doc-abort-mid",
            file_key="documents/doc-abort-mid.txt",
            filename="abort.txt",
            attempt_seq=seq1,
        )

    assert result.status == "superseded"
    assert result.successful_chunks == 0
    assert mock_embed.call_count == 1
    mock_storage.upload_text.assert_not_called()
    mock_qdrant.upsert.assert_not_called()


def test_ingest_from_storage_serializes_concurrent_documents():
    """Hai tài liệu khác nhau nạp nền cùng lúc phải chạy tuần tự qua _ingest_execution_lock."""
    mock_storage = MagicMock()
    mock_storage.download_file.return_value = "Nội dung tài liệu thử nghiệm.".encode()
    mock_qdrant = MagicMock()
    mock_qdrant.collection_exists.return_value = True
    mock_embedding = MagicMock()

    state_lock = threading.Lock()
    active_count = 0
    max_active = 0

    def _slow_embed(texts: list[str], **_kwargs) -> list[list[float]]:
        nonlocal active_count, max_active
        with state_lock:
            active_count += 1
            max_active = max(max_active, active_count)
        try:
            time.sleep(0.05)
            return [[0.1] * 768 for _ in texts]
        finally:
            with state_lock:
                active_count -= 1

    mock_embedding.embed_texts.side_effect = _slow_embed

    with patch("app.services.ingestion.pipeline.get_qdrant_client", return_value=mock_qdrant):
        pipeline = IngestionPipeline(embed_service=mock_embedding, storage=mock_storage)

    seq1 = pipeline.register_document_attempt("doc-seq-1")
    seq2 = pipeline.register_document_attempt("doc-seq-2")

    with (
        patch("app.services.ingestion.pipeline.init_collection"),
        ThreadPoolExecutor(max_workers=2) as executor,
    ):
        future1 = executor.submit(
            pipeline.ingest_from_storage,
            document_id="doc-seq-1",
            file_key="documents/doc-seq-1.txt",
            filename="doc1.txt",
            attempt_seq=seq1,
        )
        future2 = executor.submit(
            pipeline.ingest_from_storage,
            document_id="doc-seq-2",
            file_key="documents/doc-seq-2.txt",
            filename="doc2.txt",
            attempt_seq=seq2,
        )
        result1 = future1.result(timeout=2.0)
        result2 = future2.result(timeout=2.0)

    assert max_active == 1
    assert result1.status == "success"
    assert result2.status == "success"


def test_ingest_from_storage_logs_stage_timings(caplog):
    """Kiểm tra pipeline ghi log tiến độ gọn cho từng chặng download -> convert -> chunk -> embed -> upsert."""
    mock_storage = MagicMock()
    mock_storage.download_file.return_value = "Nội dung quy chế đào tạo.".encode()
    mock_qdrant = MagicMock()
    mock_qdrant.collection_exists.return_value = True
    mock_embedding = MagicMock()
    mock_embedding.embed_texts.return_value = [[0.1] * 768]

    with patch("app.services.ingestion.pipeline.get_qdrant_client", return_value=mock_qdrant):
        pipeline = IngestionPipeline(embed_service=mock_embedding, storage=mock_storage)

    with (
        caplog.at_level("INFO", logger=settings.APP_NAME),
        patch("app.services.ingestion.pipeline.init_collection"),
    ):
        result = pipeline.ingest_from_storage(
            document_id="doc-log-1",
            file_key="documents/doc-log-1.txt",
            filename="log.txt",
        )

    assert result.status == "success"
    messages = "\n".join(record.getMessage() for record in caplog.records)
    assert "[Ingest doc=doc-log-1] Tải 'documents/doc-log-1.txt'" in messages
    assert "Trích xuất Markdown cho 'log.txt'" in messages
    assert "Đã tách 1 chunks trong" in messages
    assert "Hoàn tất tạo embedding cho 1 chunks trong" in messages
    assert "[Ingest doc=doc-log-1] Hoàn tất nạp 'log.txt' (status=success, chunks=1/1)" in messages


def test_pipeline_rechecks_superseded_before_and_between_writes_and_rolls_back():
    """Nếu thao tác mới chen vào ngay trước hoặc giữa các bước ghi Storage/Qdrant, phải dừng và rollback."""
    mock_storage = MagicMock()
    mock_qdrant = MagicMock()
    mock_qdrant.collection_exists.return_value = True
    mock_embedding = MagicMock()
    mock_embedding.embed_texts.return_value = [[0.2] * 768]

    with patch("app.services.ingestion.pipeline.get_qdrant_client", return_value=mock_qdrant):
        pipeline = IngestionPipeline(embed_service=mock_embedding, storage=mock_storage)

    # 1. Superseded ngay trước khi ghi Markdown đầu tiên (sau embed_texts và dựng points)
    abort_checks = iter([False, True])
    with patch("app.services.ingestion.pipeline.init_collection"):
        res_before_write = pipeline.ingest_bytes(
            file_bytes="Nội dung kiểm thử.".encode(),
            filename="test.txt",
            metadata={"document_id": "doc-before-write"},
            upload_extracted_markdown=True,
            should_abort=lambda: next(abort_checks),
        )

    assert res_before_write.status == "superseded"
    mock_storage.upload_text.assert_not_called()
    mock_qdrant.delete.assert_not_called()
    mock_qdrant.upsert.assert_not_called()

    # 2. Superseded trong lúc đang upload Markdown -> xóa file vừa upload, không đụng Qdrant
    mock_storage.reset_mock()
    mock_qdrant.reset_mock()
    mock_storage.download_file.return_value = "Nội dung kiểm thử upload.".encode()
    seq_upload = pipeline.register_document_attempt("doc-write-abort")

    def _abort_during_upload(*_args, **_kwargs) -> None:
        pipeline.register_document_attempt("doc-write-abort")

    mock_storage.upload_text.side_effect = _abort_during_upload

    with patch("app.services.ingestion.pipeline.init_collection"):
        res_after_upload = pipeline.ingest_from_storage(
            document_id="doc-write-abort",
            file_key="documents/doc-write-abort.txt",
            filename="write_abort.txt",
            attempt_seq=seq_upload,
        )

    assert res_after_upload.status == "superseded"
    mock_storage.upload_text.assert_called_once()
    mock_storage.delete_file.assert_called_once_with("extracted/doc-write-abort.md")
    mock_qdrant.delete.assert_not_called()
    mock_qdrant.upsert.assert_not_called()

    # 3. Superseded sau batch upsert đầu tiên -> dừng trước batch 2 và rollback cả Qdrant + Markdown
    mock_storage.reset_mock()
    mock_qdrant.reset_mock()
    mock_storage.upload_text.side_effect = None
    many_chunks_text = "\n\n".join(f"Đoạn số {i}" for i in range(120)).encode()
    mock_storage.download_file.return_value = many_chunks_text
    mock_embedding.embed_texts.side_effect = lambda texts, **_kwargs: [[0.3] * 768 for _ in texts]
    seq_upsert = pipeline.register_document_attempt("doc-upsert-abort")

    with (
        patch("app.services.ingestion.pipeline.init_collection"),
        patch.object(
            pipeline,
            "text_chunker",
            MagicMock(
                split_documents=MagicMock(
                    return_value=[
                        Chunk(
                            content=f"chunk {i}",
                            chunk_index=i,
                            metadata={"document_id": "doc-upsert-abort"},
                        )
                        for i in range(120)
                    ]
                )
            ),
        ),
    ):
        mock_qdrant.upsert.side_effect = (
            lambda **_kwargs: pipeline.register_document_attempt("doc-upsert-abort")
        )
        res_during_upsert = pipeline.ingest_from_storage(
            document_id="doc-upsert-abort",
            file_key="documents/doc-upsert-abort.txt",
            filename="upsert_abort.txt",
            attempt_seq=seq_upsert,
        )

    assert res_during_upsert.status == "superseded"
    assert mock_qdrant.upsert.call_count == 1
    assert mock_qdrant.delete.call_count == 2
    mock_storage.delete_file.assert_called_once_with("extracted/doc-upsert-abort.md")


def test_callback_uses_exponential_backoff_for_five_attempts():
    """Callback lỗi 503 liên tiếp phải thử đủ 5 lần với độ trễ lũy thừa [1s, 2s, 4s, 8s]."""
    callback_url = "http://localhost:8080/api/internal/documents/doc-cb-5/rag-status"
    payload = IngestFromStorageRequest(
        document_id="doc-cb-5",
        file_key="documents/doc-cb-5.pdf",
        filename="cb5.pdf",
        callback_url=callback_url,
    )
    req = httpx.Request("POST", callback_url)
    resp_503 = httpx.Response(503, request=req)

    with (
        patch(
            "app.api.v1.routers.documents.ingestion_pipeline.ingest_from_storage",
            return_value=IngestionResult(
                total_files=1,
                total_chunks=2,
                successful_chunks=2,
                failed_files=[],
                status="success",
            ),
        ),
        patch(
            "app.api.v1.routers.documents.httpx.post",
            side_effect=httpx.HTTPStatusError("503", request=req, response=resp_503),
        ) as mock_post,
        patch("app.api.v1.routers.documents.time.sleep") as mock_sleep,
    ):
        _run_storage_ingestion_task(payload)

    assert mock_post.call_count == 5
    assert [call_arg.args[0] for call_arg in mock_sleep.call_args_list] == [
        1.0,
        2.0,
        4.0,
        8.0,
    ]


def test_ingest_path_applies_manifest_title_and_description(tmp_path):
    """Kiểm tra load_manifest_metadata + ingest_path gắn đúng title và description vào vector embedding và payload."""
    docs_dir = tmp_path / "docs"
    sub_dir = docs_dir / "01_Toan_truong"
    sub_dir.mkdir(parents=True)
    doc_file = sub_dir / "quy_che.txt"
    doc_file.write_text(
        "Sinh viên đăng ký tối thiểu 10 tín chỉ và tối đa 28 tín chỉ mỗi học kỳ.",
        encoding="utf-8",
    )

    manifest_file = docs_dir / "manifest.json"
    manifest_file.write_text(
        json.dumps(
            [
                {
                    "path": "01_Toan_truong/quy_che.txt",
                    "folder": "01_Toan_truong",
                    "title": "Quy chế đào tạo 2025",
                    "description": "Quy định 10-28 tín chỉ mỗi học kỳ chính.",
                    "allow_download": True,
                }
            ],
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    metadata_by_file = load_manifest_metadata(manifest_file)
    mock_embedding = MagicMock()
    mock_embedding.embed_texts.return_value = [[0.25] * 768]
    mock_qdrant = MagicMock()
    mock_qdrant.collection_exists.return_value = True

    with patch("app.services.ingestion.pipeline.get_qdrant_client", return_value=mock_qdrant):
        test_pipeline = IngestionPipeline(embed_service=mock_embedding)
        result = test_pipeline.ingest_path(
            docs_dir,
            metadata_by_file=metadata_by_file,
        )

    assert result.status == "success"
    assert result.successful_chunks == 1

    embedded_inputs = mock_embedding.embed_texts.call_args.args[0]
    assert embedded_inputs[0].startswith(
        "[Tài liệu: Quy chế đào tạo 2025 | Mô tả: Quy định 10-28 tín chỉ mỗi học kỳ chính.]\n"
    )

    upserted_points = mock_qdrant.upsert.call_args.kwargs["points"]
    assert upserted_points[0].payload["title"] == "Quy chế đào tạo 2025"
    assert upserted_points[0].payload["description"] == "Quy định 10-28 tín chỉ mỗi học kỳ chính."


