from typing import Any

from qdrant_client import QdrantClient
from qdrant_client.http.models import FieldCondition, Filter, MatchAny

from app.core.config import settings
from app.core.exceptions import EmbeddingError, EmbeddingTimeoutError, RetrievalError
from app.core.logging import logger
from app.db.qdrant import get_qdrant_client
from app.schemas.response import RetrievedChunk
from app.services.embedding import EmbeddingService, embedding_service


class VectorRetriever:
    """Truy xuất các đoạn văn bản liên quan nhất từ Qdrant Vector DB."""

    def __init__(
        self,
        qdrant_client: QdrantClient | None = None,
        embed_service: EmbeddingService | None = None,
    ):
        self._custom_client = qdrant_client
        self.embedding_service = embed_service or embedding_service
        self.collection_name = settings.QDRANT_COLLECTION

    @property
    def client(self) -> QdrantClient:
        if self._custom_client is not None:
            return self._custom_client
        return get_qdrant_client()

    @staticmethod
    def _normalize_allowed_document_ids(
        allowed_document_ids: list[str] | None,
    ) -> list[str] | None:
        """Chuẩn hóa danh sách document_id được phép truy xuất; None = không lọc."""
        if allowed_document_ids is None:
            return None
        return list(
            dict.fromkeys(
                cleaned
                for doc_id in allowed_document_ids
                if doc_id is not None and (cleaned := str(doc_id).strip())
            )
        )

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        score_threshold: float | None = None,
        allowed_document_ids: list[str] | None = None,
    ) -> list[RetrievedChunk]:
        """Tìm top_k đoạn văn bản có ngữ nghĩa gần nhất với câu truy vấn."""
        cleaned_query = query.strip()
        if not cleaned_query:
            return []

        normalized_allowed_ids = self._normalize_allowed_document_ids(allowed_document_ids)
        if normalized_allowed_ids is not None and len(normalized_allowed_ids) == 0:
            logger.info("Danh sách allowed_document_ids rỗng; bỏ qua truy xuất Qdrant.")
            return []

        try:
            # 1. Kiểm tra collection có tồn tại không (nếu chưa có thì trả danh sách rỗng, không lỗi 500)
            if not self.client.collection_exists(self.collection_name):
                logger.warning("Collection '%s' chưa tồn tại khi truy xuất.", self.collection_name)
                return []

            # 2. Chuyển câu hỏi thành vector 768 chiều
            query_vector = self.embedding_service.embed_query(cleaned_query)

            # 3. Truy vấn Qdrant bằng phương thức query_points
            effective_threshold = (
                settings.RETRIEVAL_SCORE_THRESHOLD
                if score_threshold is None
                else score_threshold
            )
            query_kwargs: dict[str, Any] = {
                "collection_name": self.collection_name,
                "query": query_vector,
                "limit": top_k,
                "score_threshold": effective_threshold,
                "with_payload": True,
            }
            if normalized_allowed_ids is not None:
                query_kwargs["query_filter"] = Filter(
                    must=[
                        FieldCondition(
                            key="document_id",
                            match=MatchAny(any=normalized_allowed_ids),
                        )
                    ]
                )
            response = self.client.query_points(**query_kwargs)

            # 4. Chuyển đổi kết quả ScoredPoint sang schema RetrievedChunk
            chunks: list[RetrievedChunk] = []
            for point in response.points:
                payload = point.payload or {}
                content = payload.get("content", "")
                if not content:
                    continue

                raw_doc_id = payload.get("document_id")
                raw_char_start = payload.get("char_start")
                raw_char_end = payload.get("char_end")

                chunks.append(
                    RetrievedChunk(
                        id=str(point.id),
                        content=content,
                        score=float(point.score),
                        chunk_index=int(payload.get("chunk_index", 0)),
                        document_id=str(raw_doc_id) if raw_doc_id is not None else None,
                        filename=payload.get("filename"),
                        page_number=payload.get("page_number"),
                        char_start=int(raw_char_start) if raw_char_start is not None else None,
                        char_end=int(raw_char_end) if raw_char_end is not None else None,
                        metadata=payload,
                    )
                )

            logger.info("Truy xuất được %d chunks cho truy vấn: %r", len(chunks), cleaned_query)
            return chunks

        except (EmbeddingTimeoutError, EmbeddingError, RetrievalError):
            raise
        except Exception as e:
            logger.error("Lỗi khi truy xuất Qdrant: %s", str(e))
            raise RetrievalError(f"Không thể truy xuất dữ liệu từ Qdrant: {e}") from e

    def retrieve_multi_queries(
        self,
        queries: list[str],
        top_k_per_query: int = 4,
        max_total_chunks: int = 8,
        score_threshold: float | None = None,
        allowed_document_ids: list[str] | None = None,
    ) -> list[RetrievedChunk]:
        """Truy xuất Qdrant cho danh sách các câu truy vấn con, gộp cân bằng theo vòng (round-robin) và khử trùng lặp."""
        cleaned_queries = [q.strip() for q in queries if q and q.strip()]
        if not cleaned_queries:
            return []

        normalized_allowed_ids = self._normalize_allowed_document_ids(allowed_document_ids)
        if normalized_allowed_ids is not None and len(normalized_allowed_ids) == 0:
            logger.info("Danh sách allowed_document_ids rỗng; bỏ qua truy xuất đa truy vấn.")
            return []

        if len(cleaned_queries) == 1:
            return self.retrieve(
                query=cleaned_queries[0],
                top_k=top_k_per_query,
                score_threshold=score_threshold,
                allowed_document_ids=normalized_allowed_ids,
            )

        per_query_results: list[list[RetrievedChunk]] = []
        for sub_query in cleaned_queries:
            sub_chunks = self.retrieve(
                query=sub_query,
                top_k=top_k_per_query,
                score_threshold=score_threshold,
                allowed_document_ids=normalized_allowed_ids,
            )
            per_query_results.append(sub_chunks)

        # Gộp theo kiểu xen kẽ (round-robin) để đảm bảo mọi nhánh câu hỏi đều có đại diện
        merged_by_id: dict[str, RetrievedChunk] = {}
        max_branch_chunks = max((len(branch_chunks) for branch_chunks in per_query_results), default=0)

        for rank_idx in range(max_branch_chunks):
            for branch_chunks in per_query_results:
                if rank_idx >= len(branch_chunks):
                    continue
                candidate = branch_chunks[rank_idx]
                existing = merged_by_id.get(candidate.id)
                if existing is None:
                    if len(merged_by_id) < max_total_chunks:
                        merged_by_id[candidate.id] = candidate
                elif candidate.score > existing.score:
                    merged_by_id[candidate.id] = candidate

        merged_chunks = list(merged_by_id.values())
        per_query_counts = [len(branch_chunks) for branch_chunks in per_query_results]
        logger.info(
            "retrieve_multi_queries | branches=%d | per_query_hits=%s | merged=%d/%d",
            len(cleaned_queries),
            per_query_counts,
            len(merged_chunks),
            max_total_chunks,
        )
        return merged_chunks


# Instance mặc định dùng cho toàn ứng dụng
vector_retriever = VectorRetriever()
