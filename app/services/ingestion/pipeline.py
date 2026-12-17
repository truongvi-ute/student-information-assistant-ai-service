import contextlib
import re
import threading
import time
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any

from qdrant_client.http.models import (
    FieldCondition,
    Filter,
    FilterSelector,
    MatchValue,
    PointStruct,
)

from app.core.config import settings
from app.core.exceptions import IngestionError, VectorDBError
from app.core.logging import logger
from app.db.qdrant import get_qdrant_client, init_collection
from app.schemas.document import (
    Chunk,
    ExtractedDocument,
    IngestionResult,
    validate_safe_document_id,
)
from app.services.embedding import EmbeddingService, embedding_service
from app.services.ingestion.chunker import TextChunker, text_chunker
from app.services.ingestion.loader import DocumentLoader, document_loader
from app.services.storage import StorageAdapter, storage_adapter

_UUID_PREFIX_RE = re.compile(
    r"^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}_"
)
_MAX_CONTEXT_PART_LEN = 100


class IngestionPipeline:
    """Điều phối toàn bộ dây chuyền nạp tài liệu vào Qdrant Vector DB."""

    def __init__(
        self,
        loader: DocumentLoader | None = None,
        chunker: TextChunker | None = None,
        embed_service: EmbeddingService | None = None,
        storage: StorageAdapter | None = None,
    ):
        self.document_loader = loader or document_loader
        self.text_chunker = chunker or text_chunker
        self.embedding_service = embed_service or embedding_service
        self.storage_adapter = storage or storage_adapter
        self.qdrant_client = get_qdrant_client()
        self._doc_locks: dict[str, threading.Lock] = {}
        self._doc_attempt_seq: dict[str, int] = {}
        self._doc_locks_guard = threading.Lock()
        self._ingest_execution_lock = threading.Lock()

    @staticmethod
    def _validate_document_id(document_id: str) -> str:
        """Kiểm tra document_id hợp lệ và ném IngestionError nếu vi phạm."""
        try:
            return validate_safe_document_id(document_id)
        except ValueError as e:
            raise IngestionError(str(e)) from e

    def _get_document_lock(self, document_id: str) -> threading.Lock:
        """Lấy hoặc khởi tạo lock riêng theo document_id để tuần tự hóa ingest/retry/delete."""
        with self._doc_locks_guard:
            lock = self._doc_locks.get(document_id)
            if lock is None:
                lock = threading.Lock()
                self._doc_locks[document_id] = lock
            return lock

    def register_document_attempt(self, document_id: str) -> int:
        """Cấp số thứ tự phiên xử lý mới nhất cho document_id để vô hiệu hóa các tác vụ cũ đến trễ."""
        cleaned_doc_id = self._validate_document_id(document_id)
        with self._doc_locks_guard:
            next_seq = self._doc_attempt_seq.get(cleaned_doc_id, 0) + 1
            self._doc_attempt_seq[cleaned_doc_id] = next_seq
            return next_seq

    def is_current_attempt(
        self, document_id: str, attempt_seq: int | None
    ) -> bool:
        """Kiểm tra phiên nạp hiện tại còn hiệu lực hay đã bị thay thế bởi retry/delete mới hơn."""
        if attempt_seq is None:
            return True
        cleaned_doc_id = self._validate_document_id(document_id)
        with self._doc_locks_guard:
            return self._doc_attempt_seq.get(cleaned_doc_id, 0) == attempt_seq

    @staticmethod
    def generate_point_id(source: str, chunk_index: int) -> str:
        """Sinh Point ID xác định (UUIDv5) từ nguồn và số thứ tự chunk để đảm bảo tính idempotent."""
        unique_key = f"{source}::{chunk_index}"
        return str(uuid.uuid5(uuid.NAMESPACE_URL, unique_key))

    @classmethod
    def build_extracted_markdown_key(cls, document_id: str) -> str:
        """Quy ước object key của bản Markdown chuẩn hóa trên RustFS/S3."""
        cleaned_doc_id = cls._validate_document_id(document_id)
        return f"extracted/{cleaned_doc_id}.md"

    @staticmethod
    def _normalize_context_part(
        value: Any, max_len: int = _MAX_CONTEXT_PART_LEN
    ) -> str:
        """Chuẩn hóa khoảng trắng và giới hạn độ dài tối đa mỗi phần ngữ cảnh."""
        if not value:
            return ""
        cleaned = " ".join(str(value).split())
        if len(cleaned) <= max_len:
            return cleaned
        return cleaned[:max_len].rstrip()

    @classmethod
    def _build_embedding_text(cls, chunk: Chunk) -> str:
        """Ghép title (fallback filename) và description vào đầu chunk khi tạo vector."""
        meta = chunk.metadata or {}
        raw_title = str(meta.get("title") or meta.get("document_title") or "").strip()
        raw_filename = str(meta.get("filename") or "").strip()
        if not raw_title and raw_filename:
            raw_title = _UUID_PREFIX_RE.sub("", raw_filename)

        doc_label = cls._normalize_context_part(raw_title)
        description = cls._normalize_context_part(meta.get("description"))

        header_parts: list[str] = []
        if doc_label:
            header_parts.append(f"Tài liệu: {doc_label}")
        if description:
            header_parts.append(f"Mô tả: {description}")

        if not header_parts:
            return chunk.content

        context_prefix = " | ".join(header_parts)
        return f"[{context_prefix}]\n{chunk.content}"

    def _delete_existing_document_points(self, document_id: str) -> None:
        """Xóa toàn bộ points cũ của document_id trong Qdrant trước khi upsert bản mới."""
        self.qdrant_client.delete(
            collection_name=settings.QDRANT_COLLECTION,
            points_selector=FilterSelector(
                filter=Filter(
                    must=[
                        FieldCondition(
                            key="document_id",
                            match=MatchValue(value=document_id),
                        )
                    ]
                )
            ),
            wait=True,
        )

    def delete_document(
        self,
        document_id: str,
        delete_extracted_markdown: bool = True,
    ) -> None:
        """Xóa toàn bộ vector của document_id khỏi Qdrant và dọn best-effort bản Markdown đã trích xuất."""
        cleaned_doc_id = self._validate_document_id(document_id)
        # Vô hiệu hóa ngay mọi phiên nạp nền cũ của tài liệu này đang xếp hàng hoặc đang tạo embedding
        self.register_document_attempt(cleaned_doc_id)

        with self._get_document_lock(cleaned_doc_id):
            try:
                if self.qdrant_client.collection_exists(settings.QDRANT_COLLECTION):
                    self._delete_existing_document_points(cleaned_doc_id)
                    logger.info(
                        "Đã xóa toàn bộ vector của tài liệu '%s' khỏi Qdrant collection '%s'.",
                        cleaned_doc_id,
                        settings.QDRANT_COLLECTION,
                    )
                else:
                    logger.info(
                        "Collection '%s' chưa tồn tại khi xóa tài liệu '%s', bỏ qua.",
                        settings.QDRANT_COLLECTION,
                        cleaned_doc_id,
                    )
            except Exception as e:
                logger.error(
                    "Lỗi khi xóa vector của tài liệu '%s' khỏi Qdrant: %s",
                    cleaned_doc_id,
                    str(e),
                )
                raise VectorDBError(
                    f"Không thể xóa vector của tài liệu '{cleaned_doc_id}' khỏi Qdrant: {e}"
                ) from e

            if delete_extracted_markdown:
                extracted_key = self.build_extracted_markdown_key(cleaned_doc_id)
                try:
                    self.storage_adapter.delete_file(extracted_key)
                except Exception as storage_err:
                    logger.warning(
                        "Không thể xóa bản Markdown '%s' trên Storage cho tài liệu đã lưu trữ: %s",
                        extracted_key,
                        str(storage_err),
                    )

    def _index_documents(
        self,
        extracted_documents: list[ExtractedDocument],
        total_files: int,
        failed_files: list[str],
        upload_extracted_markdown: bool = False,
        should_abort: Callable[[], bool] | None = None,
    ) -> IngestionResult:
        """Thực thi phần chung: cắt chunk -> tạo embedding -> lưu Markdown (nếu cần) -> upsert vào Qdrant."""
        if not extracted_documents:
            return IngestionResult(
                total_files=total_files,
                failed_files=failed_files,
                status="empty",
            )

        chunk_start = time.perf_counter()
        chunks = self.text_chunker.split_documents(extracted_documents)
        if not chunks:
            logger.warning("Không tạo được chunk nào từ các tài liệu.")
            return IngestionResult(
                total_files=total_files,
                failed_files=failed_files,
                status="no_chunks",
            )
        logger.info(
            "Đã tách %d chunks trong %.2fs.",
            len(chunks),
            time.perf_counter() - chunk_start,
        )

        doc_contents: dict[str, str] = {}
        for doc in extracted_documents:
            raw_doc_id = doc.metadata.get("document_id")
            if raw_doc_id is not None and str(raw_doc_id).strip():
                safe_doc_id = self._validate_document_id(str(raw_doc_id))
                doc_contents[safe_doc_id] = doc.content

        logger.info("Đang tạo embedding cho %d chunks...", len(chunks))
        embed_start = time.perf_counter()
        texts = [self._build_embedding_text(c) for c in chunks]
        if should_abort is not None:
            embeddings = self.embedding_service.embed_texts(
                texts, should_abort=should_abort
            )
        else:
            embeddings = self.embedding_service.embed_texts(texts)

        def _superseded_result() -> IngestionResult:
            logger.info(
                "Phiên nạp của tài liệu %s đã bị thay thế bởi thao tác mới hơn; hủy ghi Storage/Qdrant.",
                list(doc_contents.keys()),
            )
            return IngestionResult(
                total_files=total_files,
                total_chunks=len(chunks),
                successful_chunks=0,
                failed_files=failed_files,
                status="superseded",
            )

        def _rollback_written_data(*, include_qdrant: bool) -> None:
            for doc_id in doc_contents:
                if include_qdrant:
                    with contextlib.suppress(Exception):
                        self._delete_existing_document_points(doc_id)
                if upload_extracted_markdown:
                    with contextlib.suppress(Exception):
                        self.storage_adapter.delete_file(
                            self.build_extracted_markdown_key(doc_id)
                        )

        if should_abort is not None and should_abort():
            return _superseded_result()
        logger.info(
            "Hoàn tất tạo embedding cho %d chunks trong %.2fs.",
            len(chunks),
            time.perf_counter() - embed_start,
        )

        points: list[PointStruct] = []
        for chunk, vector in zip(chunks, embeddings, strict=True):
            doc_id = chunk.metadata.get("document_id")
            id_source = (
                f"doc:{doc_id}"
                if doc_id
                else chunk.metadata.get("source", "unknown")
            )
            point_id = self.generate_point_id(str(id_source), chunk.chunk_index)
            payload = {
                "content": chunk.content,
                "chunk_index": chunk.chunk_index,
                "char_start": chunk.char_start,
                "char_end": chunk.char_end,
                **chunk.metadata,
            }
            points.append(PointStruct(id=point_id, vector=vector, payload=payload))

        if should_abort is not None and should_abort():
            return _superseded_result()

        if upload_extracted_markdown:
            for doc_id, markdown_content in doc_contents.items():
                extracted_key = self.build_extracted_markdown_key(doc_id)
                self.storage_adapter.upload_text(extracted_key, markdown_content)
                logger.info("Đã lưu bản Markdown chuẩn hóa lên Storage: %s", extracted_key)
            if should_abort is not None and should_abort():
                _rollback_written_data(include_qdrant=False)
                return _superseded_result()

        for doc_id in doc_contents:
            self._delete_existing_document_points(doc_id)

        logger.info(
            "Đang lưu %d points vào Qdrant collection '%s'...",
            len(points),
            settings.QDRANT_COLLECTION,
        )
        upsert_start = time.perf_counter()
        batch_size = 100
        try:
            for i in range(0, len(points), batch_size):
                if should_abort is not None and should_abort():
                    _rollback_written_data(include_qdrant=True)
                    return _superseded_result()
                batch = points[i : i + batch_size]
                self.qdrant_client.upsert(
                    collection_name=settings.QDRANT_COLLECTION,
                    points=batch,
                )
                if should_abort is not None and should_abort():
                    _rollback_written_data(include_qdrant=True)
                    return _superseded_result()
        except Exception:
            _rollback_written_data(include_qdrant=True)
            raise

        logger.info(
            "Nạp thành công %d chunks vào Qdrant trong %.2fs.",
            len(points),
            time.perf_counter() - upsert_start,
        )
        return IngestionResult(
            total_files=total_files,
            total_chunks=len(chunks),
            successful_chunks=len(points),
            failed_files=failed_files,
            status="success",
        )

    def ingest_path(
        self,
        target_path: str | Path,
        recreate_collection: bool = False,
        metadata_by_file: dict[str, dict[str, Any]] | None = None,
    ) -> IngestionResult:
        """Nạp tài liệu từ một file cục bộ hoặc toàn bộ thư mục vào Qdrant."""
        path = Path(target_path)
        if not path.exists():
            raise IngestionError(f"Đường dẫn không tồn tại: {path}")

        init_collection(self.qdrant_client, recreate=recreate_collection)

        extracted_documents: list[ExtractedDocument] = []
        failed_files: list[str] = []

        if path.is_file():
            files_to_process = [path]
            base_dir = path.parent
        else:
            files_to_process = [
                f
                for f in path.rglob("*")
                if f.is_file()
                and f.suffix.lower() in self.document_loader.SUPPORTED_EXTENSIONS
            ]
            base_dir = path

        for file_item in files_to_process:
            item_metadata: dict[str, Any] | None = None
            if metadata_by_file:
                rel_key = file_item.relative_to(base_dir).as_posix()
                item_metadata = metadata_by_file.get(rel_key) or metadata_by_file.get(
                    file_item.name
                )
            try:
                loaded_docs = self.document_loader.load_file(
                    file_item,
                    extra_metadata=item_metadata,
                )
                extracted_documents.extend(loaded_docs)
            except Exception as e:
                logger.warning("Bỏ qua file lỗi %s: %s", file_item.name, str(e))
                failed_files.append(file_item.name)

        if not extracted_documents:
            logger.warning("Không có tài liệu hợp lệ nào để nạp từ %s", path.name)

        return self._index_documents(
            extracted_documents=extracted_documents,
            total_files=len(files_to_process),
            failed_files=failed_files,
        )

    def ingest_bytes(
        self,
        file_bytes: bytes,
        filename: str,
        metadata: dict[str, Any] | None = None,
        recreate_collection: bool = False,
        upload_extracted_markdown: bool = False,
        should_abort: Callable[[], bool] | None = None,
    ) -> IngestionResult:
        """Nạp trực tiếp dữ liệu nhị phân (từ UploadFile hoặc Storage) vào Qdrant."""
        if not filename or not filename.strip():
            raise IngestionError("Thiếu tên file (filename) khi nạp tài liệu.")

        init_collection(self.qdrant_client, recreate=recreate_collection)

        convert_start = time.perf_counter()
        try:
            loaded_docs = self.document_loader.load_bytes(
                file_bytes=file_bytes,
                filename=filename,
                extra_metadata=metadata,
            )
        except Exception as e:
            logger.error("Lỗi khi nạp file từ bytes '%s': %s", filename, str(e))
            raise IngestionError(f"Không thể nạp file '{filename}': {e}") from e

        extracted_chars = sum(len(doc.content) for doc in loaded_docs)
        logger.info(
            "Trích xuất Markdown cho '%s': %d ký tự trong %.2fs.",
            filename,
            extracted_chars,
            time.perf_counter() - convert_start,
        )

        return self._index_documents(
            extracted_documents=loaded_docs,
            total_files=1,
            failed_files=[],
            upload_extracted_markdown=upload_extracted_markdown,
            should_abort=should_abort,
        )

    def ingest_from_storage(
        self,
        document_id: str,
        file_key: str,
        filename: str,
        metadata: dict[str, Any] | None = None,
        recreate_collection: bool = False,
        attempt_seq: int | None = None,
    ) -> IngestionResult:
        """Kéo file từ RustFS/S3 theo file_key, lưu bản Markdown chuẩn hóa và nạp vào Qdrant."""
        cleaned_doc_id = self._validate_document_id(document_id)
        if not self.is_current_attempt(cleaned_doc_id, attempt_seq):
            logger.info(
                "Bỏ qua phiên nạp cũ (attempt_seq=%s) cho tài liệu '%s' vì đã có thao tác mới hơn.",
                attempt_seq,
                cleaned_doc_id,
            )
            return IngestionResult(total_files=1, status="superseded")

        with self._ingest_execution_lock:
            if not self.is_current_attempt(cleaned_doc_id, attempt_seq):
                logger.info(
                    "Bỏ qua phiên nạp cũ (attempt_seq=%s) cho tài liệu '%s' vì đã có thao tác mới hơn.",
                    attempt_seq,
                    cleaned_doc_id,
                )
                return IngestionResult(total_files=1, status="superseded")

            with self._get_document_lock(cleaned_doc_id):
                total_start = time.perf_counter()
                download_start = time.perf_counter()
                file_bytes = self.storage_adapter.download_file(file_key)
                logger.info(
                    "[Ingest doc=%s] Tải '%s' (%d bytes) trong %.2fs.",
                    cleaned_doc_id,
                    file_key,
                    len(file_bytes),
                    time.perf_counter() - download_start,
                )
                merged_metadata: dict[str, Any] = {
                    **(metadata or {}),
                    "document_id": cleaned_doc_id,
                    "storage_path": file_key,
                }
                result = self.ingest_bytes(
                    file_bytes=file_bytes,
                    filename=filename,
                    metadata=merged_metadata,
                    recreate_collection=recreate_collection,
                    upload_extracted_markdown=True,
                    should_abort=lambda: not self.is_current_attempt(
                        cleaned_doc_id, attempt_seq
                    ),
                )
                if result.status == "superseded":
                    logger.info(
                        "[Ingest doc=%s] Dừng phiên nạp '%s' (status=superseded) sau %.2fs.",
                        cleaned_doc_id,
                        filename,
                        time.perf_counter() - total_start,
                    )
                    return result

                if result.successful_chunks == 0:
                    with contextlib.suppress(Exception):
                        if self.qdrant_client.collection_exists(settings.QDRANT_COLLECTION):
                            self._delete_existing_document_points(cleaned_doc_id)
                    with contextlib.suppress(Exception):
                        self.storage_adapter.delete_file(
                            self.build_extracted_markdown_key(cleaned_doc_id)
                        )
                logger.info(
                    "[Ingest doc=%s] Hoàn tất nạp '%s' (status=%s, chunks=%d/%d) trong %.2fs.",
                    cleaned_doc_id,
                    filename,
                    result.status,
                    result.successful_chunks,
                    result.total_chunks,
                    time.perf_counter() - total_start,
                )
                return result


# Instance mặc định dùng trong toàn bộ ứng dụng
ingestion_pipeline = IngestionPipeline()
