import threading
import time
from collections.abc import Callable

import google.generativeai as genai

from app.core.config import settings
from app.core.exceptions import EmbeddingError, EmbeddingTimeoutError
from app.core.logging import logger


class EmbeddingService:
    """Quản lý việc chuyển đổi văn bản sang vector embedding qua Google Gemini API."""

    RATE_LIMIT_WAIT_SECONDS = 61.0
    TRANSIENT_MAX_RETRIES = 2
    TRANSIENT_RETRY_BASE_SECONDS = 2.0

    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        rpm_limit: int | None = None,
        tpm_limit: int | None = None,
        max_retries: int = 3,
        transient_max_retries: int = TRANSIENT_MAX_RETRIES,
        timeout_seconds: float | None = None,
    ):
        self.api_key = api_key or settings.GEMINI_API_KEY
        self.model = model or settings.EMBEDDING_MODEL
        self.expected_dim = settings.QDRANT_VECTOR_SIZE
        self.rpm_limit = settings.EMBEDDING_RPM_LIMIT if rpm_limit is None else rpm_limit
        self.tpm_limit = (
            (0 if self.rpm_limit <= 0 else settings.EMBEDDING_TPM_LIMIT)
            if tpm_limit is None
            else tpm_limit
        )
        self.max_retries = max(0, max_retries)
        self.transient_max_retries = max(0, transient_max_retries)
        self.timeout_seconds = (
            settings.GEMINI_TIMEOUT_SECONDS
            if timeout_seconds is None
            else timeout_seconds
        )

        self._config_lock = threading.Lock()
        self._rate_lock = threading.Lock()
        self._configured = False
        self._window_start: float | None = None
        self._window_count = 0
        self._window_tokens = 0

    def _ensure_configured(self) -> None:
        """Cấu hình Gemini API key theo cơ chế lazy loading với HTTP REST transport."""
        if self._configured:
            return
        with self._config_lock:
            if not self._configured:
                genai.configure(api_key=self.api_key, transport="rest")
                self._configured = True

    def _validate_vector(self, vector: list[float]) -> None:
        if len(vector) != self.expected_dim:
            raise EmbeddingError(
                f"Kích thước vector ({len(vector)}) không khớp với Qdrant ({self.expected_dim})"
            )

    @staticmethod
    def _estimate_tokens(texts: list[str]) -> int:
        """Ước lượng an toàn số token cho văn bản tiếng Việt/bảng biểu (~1 ký tự ≈ 1 token)."""
        return sum(max(1, len(t)) for t in texts)

    @staticmethod
    def _is_rate_limit_error(err_msg: str) -> bool:
        lowered = err_msg.lower()
        return (
            "429" in err_msg
            or "quota" in lowered
            or "rate limit" in lowered
            or "resource exhausted" in lowered
        )

    @staticmethod
    def _is_daily_quota_error(err_msg: str) -> bool:
        lowered = err_msg.lower()
        return any(
            marker in lowered
            for marker in ("perday", "per day", "daily", "requestsperday", "embedcontentrequestsperday")
        )

    @staticmethod
    def _is_timeout_error(exc: Exception, err_msg: str) -> bool:
        lowered = err_msg.lower()
        return isinstance(exc, TimeoutError) or any(
            marker in lowered for marker in ("timeout", "timed out", "deadline")
        )

    @classmethod
    def _is_transient_error(cls, exc: Exception, err_msg: str) -> bool:
        lowered = err_msg.lower()
        return cls._is_timeout_error(exc, err_msg) or any(
            marker in lowered
            for marker in (
                "500",
                "502",
                "503",
                "504",
                "unavailable",
                "connection",
                "reset",
            )
        )

    def _record_batch_completion(
        self,
        count: int,
        estimated_tokens: int,
        *,
        was_retried: bool,
    ) -> None:
        """Cập nhật cửa sổ rate khi vừa retry 429 mà không đẩy mốc thời gian của batch thường."""
        if not was_retried:
            return
        with self._rate_lock:
            if self.rpm_limit <= 0 and self.tpm_limit <= 0:
                return
            now = time.monotonic()
            if self._window_start is None or now - self._window_start >= 60.0:
                self._window_start = now
                self._window_count = count
                self._window_tokens = estimated_tokens
            else:
                self._window_count += count
                self._window_tokens += estimated_tokens

    def _wait_for_rate_window(
        self,
        count: int,
        estimated_tokens: int = 0,
        *,
        should_abort: Callable[[], bool] | None = None,
    ) -> bool:
        """Chủ động chờ sang cửa sổ 60s mới nếu sắp vượt ngưỡng rpm_limit hoặc tpm_limit."""
        with self._rate_lock:
            if should_abort is not None and should_abort():
                return False
            if self.rpm_limit <= 0 and self.tpm_limit <= 0:
                return True

            now = time.monotonic()
            if self._window_start is None or now - self._window_start >= 60.0:
                self._window_start = now
                self._window_count = 0
                self._window_tokens = 0

            exceeds_rpm = self.rpm_limit > 0 and self._window_count + count > self.rpm_limit
            exceeds_tpm = (
                self.tpm_limit > 0
                and self._window_tokens > 0
                and self._window_tokens + estimated_tokens > self.tpm_limit
            )

            if exceeds_rpm or exceeds_tpm:
                # Cộng thêm 1s đệm (61s) để chắc chắn cửa sổ 1 phút của Gemini đã reset
                wait_seconds = max(0.0, self.RATE_LIMIT_WAIT_SECONDS - (now - self._window_start))
                if wait_seconds > 0:
                    logger.info(
                        "Sắp chạm ngưỡng phút (%d/%d chunks, ~%d/%d tokens). Chờ %.1fs trước khi gửi tiếp %d chunks...",
                        self._window_count,
                        self.rpm_limit,
                        self._window_tokens,
                        self.tpm_limit,
                        wait_seconds,
                        count,
                    )
                    time.sleep(wait_seconds)
                self._window_start = time.monotonic()
                self._window_count = 0
                self._window_tokens = 0
                if should_abort is not None and should_abort():
                    return False

            self._window_count += count
            self._window_tokens += estimated_tokens
            return True

    def _call_embed_with_status(
        self,
        content: str | list[str],
        task_type: str,
        error_prefix: str,
        *,
        retry_on_rate_limit: bool = True,
        retry_transient: bool = True,
        should_abort: Callable[[], bool] | None = None,
    ) -> tuple[list[float] | list[list[float]], bool]:
        """Gọi Gemini Embedding API; trả về vector kèm cờ cho biết có phải retry 429 hay không."""
        self._ensure_configured()
        rate_limit_attempts = 0
        transient_attempts = 0
        was_rate_limited = False

        while True:
            if should_abort is not None and should_abort():
                return [], was_rate_limited
            try:
                result = genai.embed_content(
                    model=self.model,
                    content=content,
                    task_type=task_type,
                    output_dimensionality=self.expected_dim,
                    request_options={"timeout": self.timeout_seconds},
                )
                return result["embedding"], was_rate_limited
            except Exception as e:
                err_msg = str(e)
                if self._is_rate_limit_error(err_msg):
                    if self._is_daily_quota_error(err_msg):
                        logger.error("Gemini Embedding đã hết hạn mức ngày (RPD): %s", err_msg)
                        raise EmbeddingError(
                            f"{error_prefix}: Gemini Embedding đã hết hạn mức ngày (RPD): {e}"
                        ) from e
                    if retry_on_rate_limit and rate_limit_attempts < self.max_retries:
                        if should_abort is not None and should_abort():
                            return [], was_rate_limited
                        rate_limit_attempts += 1
                        was_rate_limited = True
                        logger.warning(
                            "Gemini Embedding chạm giới hạn 429 (lần %d/%d). Chờ %.0fs sang phút mới rồi thử lại...",
                            rate_limit_attempts,
                            self.max_retries,
                            self.RATE_LIMIT_WAIT_SECONDS,
                        )
                        time.sleep(self.RATE_LIMIT_WAIT_SECONDS)
                        if should_abort is not None and should_abort():
                            return [], was_rate_limited
                        continue
                    logger.error("Lỗi khi gọi Gemini Embedding API: %s", err_msg)
                    raise EmbeddingError(f"{error_prefix}: {e}") from e

                if (
                    retry_transient
                    and transient_attempts < self.transient_max_retries
                    and self._is_transient_error(e, err_msg)
                ):
                    if should_abort is not None and should_abort():
                        return [], was_rate_limited
                    delay = self.TRANSIENT_RETRY_BASE_SECONDS * (2**transient_attempts)
                    transient_attempts += 1
                    logger.warning(
                        "Gemini Embedding gặp lỗi thoáng qua (lần %d/%d): %s. Thử lại sau %.1fs...",
                        transient_attempts,
                        self.transient_max_retries,
                        err_msg,
                        delay,
                    )
                    time.sleep(delay)
                    if should_abort is not None and should_abort():
                        return [], was_rate_limited
                    continue

                if self._is_timeout_error(e, err_msg):
                    logger.error("Quá thời gian chờ khi gọi Gemini Embedding API: %s", err_msg)
                    raise EmbeddingTimeoutError(f"{error_prefix}: {e}") from e

                logger.error("Lỗi khi gọi Gemini Embedding API: %s", err_msg)
                raise EmbeddingError(f"{error_prefix}: {e}") from e

    def _call_embed(
        self,
        content: str | list[str],
        task_type: str,
        error_prefix: str,
        *,
        retry_on_rate_limit: bool = True,
        retry_transient: bool = True,
    ) -> list[float] | list[list[float]]:
        """Gọi Gemini Embedding API; hỗ trợ chờ 61s với 429 phút và retry ngắn lỗi thoáng qua."""
        embeddings, _ = self._call_embed_with_status(
            content=content,
            task_type=task_type,
            error_prefix=error_prefix,
            retry_on_rate_limit=retry_on_rate_limit,
            retry_transient=retry_transient,
        )
        return embeddings

    def embed_texts(
        self,
        texts: list[str],
        batch_size: int | None = None,
        should_abort: Callable[[], bool] | None = None,
    ) -> list[list[float]]:
        """Tạo embedding cho danh sách đoạn văn bản theo từng mẻ (batch) vừa giới hạn TPM/RPM."""
        if not texts:
            return []
        resolved_batch_size = (
            settings.EMBEDDING_BATCH_SIZE if batch_size is None else batch_size
        )
        if resolved_batch_size <= 0:
            raise ValueError("batch_size phải lớn hơn 0")

        effective_batch_size = (
            min(resolved_batch_size, self.rpm_limit)
            if self.rpm_limit > 0
            else resolved_batch_size
        )
        all_embeddings: list[list[float]] = []

        idx = 0
        total = len(texts)
        while idx < total:
            if should_abort is not None and should_abort():
                return []

            batch: list[str] = []
            batch_tokens = 0
            while idx < total and len(batch) < effective_batch_size:
                next_text = texts[idx]
                next_tokens = max(1, len(next_text))
                if (
                    batch
                    and self.tpm_limit > 0
                    and batch_tokens + next_tokens > self.tpm_limit
                ):
                    break
                batch.append(next_text)
                batch_tokens += next_tokens
                idx += 1

            if not self._wait_for_rate_window(
                len(batch),
                estimated_tokens=batch_tokens,
                should_abort=should_abort,
            ):
                return []

            batch_embeddings, was_retried = self._call_embed_with_status(
                content=batch,
                task_type="retrieval_document",
                error_prefix="Lỗi tạo embedding",
                should_abort=should_abort,
            )
            if should_abort is not None and should_abort():
                return []

            for emb in batch_embeddings:
                self._validate_vector(emb)
            self._record_batch_completion(
                len(batch),
                batch_tokens,
                was_retried=was_retried,
            )
            all_embeddings.extend(batch_embeddings)

        return all_embeddings

    def embed_query(self, query: str) -> list[float]:
        """Tạo embedding cho một câu truy vấn tìm kiếm."""
        # task_type khác khi embed câu hỏi (retrieval_query) so với nạp tài liệu
        vector: list[float] = self._call_embed(
            content=query,
            task_type="retrieval_query",
            error_prefix="Lỗi tạo embedding query",
            retry_on_rate_limit=False,
            retry_transient=False,
        )
        self._validate_vector(vector)
        return vector


# Instance mặc định dùng cho toàn ứng dụng
embedding_service = EmbeddingService()
