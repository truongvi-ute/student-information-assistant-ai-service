import threading
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import call, patch

import pytest

from app.core.config import settings
from app.core.exceptions import EmbeddingError, EmbeddingTimeoutError
from app.services.embedding import EmbeddingService


def test_embedding_dimension_alignment():
    """Kiểm tra số chiều vector trả về khớp chính xác với cấu hình Qdrant."""
    mock_vector = [0.01] * settings.QDRANT_VECTOR_SIZE  # 768 chiều
    mock_result = {"embedding": [mock_vector]}

    service = EmbeddingService()

    # Mock genai.embed_content để không tốn tiền API thật
    with patch("app.services.embedding.genai.embed_content", return_value=mock_result):
        vectors = service.embed_texts(["Sinh viên cần đăng ký bao nhiêu tín chỉ?"])

    assert len(vectors) == 1
    assert len(vectors[0]) == settings.QDRANT_VECTOR_SIZE


def test_embedding_dimension_mismatch_raises_error():
    """Nếu vector trả về sai số chiều Qdrant, phải ném EmbeddingError ngay."""
    service = EmbeddingService()
    bad_result = {"embedding": [[0.1] * 10]}

    with (
        patch("app.services.embedding.genai.embed_content", return_value=bad_result),
        pytest.raises(EmbeddingError, match="không khớp với Qdrant"),
    ):
        service.embed_texts(["Nội dung test"])


def test_embed_texts_waits_when_exceeding_rpm_window():
    """File vượt rpm_limit phải chủ động chờ hết cửa sổ 60s trước khi gửi tiếp."""
    mock_vector = [0.02] * settings.QDRANT_VECTOR_SIZE
    texts = [f"chunk {i}" for i in range(158)]
    service = EmbeddingService(rpm_limit=80)

    def _fake_embed(**kwargs):
        return {"embedding": [mock_vector] * len(kwargs["content"])}

    # Giả lập đồng hồ trôi 1s trước khi ngủ, rồi tăng lên +61s sau khi ngủ
    clock = iter([100.0, 100.5, 101.0, 162.0, 162.5])

    with (
        patch("app.services.embedding.genai.embed_content", side_effect=_fake_embed) as mock_embed,
        patch("app.services.embedding.time.monotonic", side_effect=clock),
        patch("app.services.embedding.time.sleep") as mock_sleep,
    ):
        vectors = service.embed_texts(texts, batch_size=40)

    assert len(vectors) == 158
    # 158 chunks với batch_size=40 -> 4 batches (40, 40, 40, 38)
    assert mock_embed.call_count == 4
    # Chỉ chờ đúng 1 lần sau 80 chunks đầu tiên (61.0 - 1.0 = 60.0s)
    mock_sleep.assert_called_once_with(60.0)


def test_embed_texts_no_wait_within_rpm_limit():
    """File nhỏ hơn hoặc bằng rpm_limit không phải chờ."""
    mock_vector = [0.03] * settings.QDRANT_VECTOR_SIZE
    texts = [f"chunk {i}" for i in range(80)]
    service = EmbeddingService(rpm_limit=80)

    def _fake_embed(**kwargs):
        return {"embedding": [mock_vector] * len(kwargs["content"])}

    with (
        patch("app.services.embedding.genai.embed_content", side_effect=_fake_embed) as mock_embed,
        patch("app.services.embedding.time.monotonic", side_effect=[10.0, 10.5]),
        patch("app.services.embedding.time.sleep") as mock_sleep,
    ):
        vectors = service.embed_texts(texts, batch_size=40)

    assert len(vectors) == 80
    assert mock_embed.call_count == 2
    mock_sleep.assert_not_called()


def test_embed_texts_no_wait_when_rpm_limit_disabled():
    """Khi rpm_limit=0 (gói trả phí), không giới hạn và không chờ."""
    mock_vector = [0.04] * settings.QDRANT_VECTOR_SIZE
    texts = [f"chunk {i}" for i in range(158)]
    service = EmbeddingService(rpm_limit=0)

    def _fake_embed(**kwargs):
        return {"embedding": [mock_vector] * len(kwargs["content"])}

    with (
        patch("app.services.embedding.genai.embed_content", side_effect=_fake_embed) as mock_embed,
        patch("app.services.embedding.time.sleep") as mock_sleep,
    ):
        vectors = service.embed_texts(texts, batch_size=64)

    assert len(vectors) == 158
    assert mock_embed.call_count == 3
    mock_sleep.assert_not_called()


def test_embed_texts_waits_when_exceeding_tpm_window():
    """File dài vượt tpm_limit phải tự chia batch vừa ngưỡng TPM và chủ động chờ sang phút mới."""
    mock_vector = [0.05] * settings.QDRANT_VECTOR_SIZE
    texts = ["A" * 800 for _ in range(50)]
    # tpm_limit=20000 -> mỗi batch tối đa 25 chunks (25*800 = 20000), batch thứ 2 chờ 60s
    service = EmbeddingService(rpm_limit=80, tpm_limit=20000)

    def _fake_embed(**kwargs):
        return {"embedding": [mock_vector] * len(kwargs["content"])}

    clock = iter([100.0, 101.0, 162.0])

    with (
        patch("app.services.embedding.genai.embed_content", side_effect=_fake_embed) as mock_embed,
        patch("app.services.embedding.time.monotonic", side_effect=clock),
        patch("app.services.embedding.time.sleep") as mock_sleep,
    ):
        vectors = service.embed_texts(texts, batch_size=40)

    assert len(vectors) == 50
    assert mock_embed.call_count == 2
    mock_sleep.assert_called_once_with(60.0)


def test_call_embed_retries_on_429_with_fixed_minute_wait():
    """Khi gặp lỗi 429 từ Gemini, chờ 61s sang phút mới rồi thử lại thành công."""
    mock_vector = [0.06] * settings.QDRANT_VECTOR_SIZE
    service = EmbeddingService(rpm_limit=80, max_retries=2)

    rate_limit_error = RuntimeError("429 Quota exceeded for minute")

    with (
        patch(
            "app.services.embedding.genai.embed_content",
            side_effect=[rate_limit_error, {"embedding": [mock_vector]}],
        ) as mock_embed,
        patch("app.services.embedding.time.sleep") as mock_sleep,
    ):
        vectors = service.embed_texts(["Nội dung test 429"])

    assert len(vectors) == 1
    assert mock_embed.call_count == 2
    mock_sleep.assert_called_once_with(61.0)


def test_embedding_service_rate_window_is_thread_safe():
    """Kiểm tra cửa sổ RPM/TPM của EmbeddingService an toàn khi nhiều luồng gọi đồng thời."""
    mock_vector = [0.07] * settings.QDRANT_VECTOR_SIZE
    service = EmbeddingService(rpm_limit=4, tpm_limit=10000)

    def _fake_embed(**kwargs):
        return {"embedding": [mock_vector] * len(kwargs["content"])}

    with (
        patch("app.services.embedding.genai.embed_content", side_effect=_fake_embed),
        patch("app.services.embedding.time.sleep") as mock_sleep,
        ThreadPoolExecutor(max_workers=4) as executor,
    ):
        futures = [
            executor.submit(service.embed_texts, [f"t-{i}-1", f"t-{i}-2"], 2)
            for i in range(4)
        ]
        results = [future.result() for future in futures]

    assert all(len(batch) == 2 for batch in results)
    assert mock_sleep.call_count == 1
    assert 0 < service._window_count <= service.rpm_limit


def test_embed_query_does_not_block_while_embed_texts_waits_for_rate_window():
    """embed_query() không được bị chặn khi luồng nạp nền đang giữ _rate_lock ngủ chờ cửa sổ RPM."""
    mock_vector = [0.08] * settings.QDRANT_VECTOR_SIZE
    service = EmbeddingService(rpm_limit=2)
    entered_sleep = threading.Event()
    release_sleep = threading.Event()

    def _fake_embed(**kwargs):
        content = kwargs["content"]
        if isinstance(content, list):
            return {"embedding": [mock_vector] * len(content)}
        return {"embedding": mock_vector}

    def _blocking_sleep(_seconds: float) -> None:
        entered_sleep.set()
        assert release_sleep.wait(timeout=2.0)

    with (
        patch("app.services.embedding.genai.configure"),
        patch("app.services.embedding.genai.embed_content", side_effect=_fake_embed),
        patch("app.services.embedding.time.sleep", side_effect=_blocking_sleep),
        ThreadPoolExecutor(max_workers=2) as executor,
    ):
        ingest_future = executor.submit(service.embed_texts, ["c1", "c2", "c3"], 2)
        assert entered_sleep.wait(timeout=2.0)

        query_future = executor.submit(service.embed_query, "Điều kiện tốt nghiệp?")
        query_vector = query_future.result(timeout=0.5)
        assert len(query_vector) == settings.QDRANT_VECTOR_SIZE

        release_sleep.set()
        ingest_vectors = ingest_future.result(timeout=2.0)

    assert len(ingest_vectors) == 3


def test_embed_texts_accounts_tokens_after_429_retry_to_prevent_cascade():
    """Sau khi retry 429 thành công, phải ghi nhận token vừa gửi để batch kế tiếp không bắn tràn cửa sổ."""
    mock_vector = [0.09] * settings.QDRANT_VECTOR_SIZE
    texts = ["A" * 800 for _ in range(30)]
    service = EmbeddingService(rpm_limit=50, tpm_limit=20000, max_retries=2)

    clock = iter([100.0, 162.0, 163.0, 224.0])
    responses = [
        RuntimeError("429 Resource Exhausted"),
        {"embedding": [mock_vector] * 20},
        {"embedding": [mock_vector] * 10},
    ]

    with (
        patch("app.services.embedding.genai.embed_content", side_effect=responses) as mock_embed,
        patch("app.services.embedding.time.monotonic", side_effect=clock),
        patch("app.services.embedding.time.sleep") as mock_sleep,
    ):
        vectors = service.embed_texts(texts, batch_size=20)

    assert len(vectors) == 30
    assert mock_embed.call_count == 3
    assert mock_sleep.call_args_list == [call(61.0), call(60.0)]


def test_embed_texts_uses_default_batch_size_from_settings():
    """Khi không truyền batch_size, embed_texts phải dùng settings.EMBEDDING_BATCH_SIZE (20)."""
    mock_vector = [0.01] * settings.QDRANT_VECTOR_SIZE
    texts = [f"chunk {i}" for i in range(45)]
    service = EmbeddingService(rpm_limit=0)

    def _fake_embed(**kwargs):
        return {"embedding": [mock_vector] * len(kwargs["content"])}

    with patch("app.services.embedding.genai.embed_content", side_effect=_fake_embed) as mock_embed:
        vectors = service.embed_texts(texts)

    assert len(vectors) == 45
    assert [len(c.kwargs["content"]) for c in mock_embed.call_args_list] == [20, 20, 5]


def test_embed_texts_fails_fast_on_daily_quota_429():
    """Khi hết hạn mức ngày (RPD), không ngủ 61s vô ích mà ném EmbeddingError ngay."""
    service = EmbeddingService(rpm_limit=0, max_retries=3)
    daily_err = RuntimeError("429 Quota exceeded for quota metric EmbedContentRequestsPerDay")

    with (
        patch("app.services.embedding.genai.embed_content", side_effect=daily_err) as mock_embed,
        patch("app.services.embedding.time.sleep") as mock_sleep,
        pytest.raises(EmbeddingError, match="RPD"),
    ):
        service.embed_texts(["Nội dung test RPD"])

    assert mock_embed.call_count == 1
    mock_sleep.assert_not_called()


def test_embed_texts_retries_transient_503_and_timeout():
    """Các lỗi thoáng qua (TimeoutError, 503) khi nạp nền được thử lại tối đa 2 lần với backoff 2s, 4s."""
    mock_vector = [0.02] * settings.QDRANT_VECTOR_SIZE
    service = EmbeddingService(rpm_limit=0, transient_max_retries=2)
    responses = [
        TimeoutError("Request timed out"),
        RuntimeError("503 Service Unavailable"),
        {"embedding": [mock_vector]},
    ]

    with (
        patch("app.services.embedding.genai.embed_content", side_effect=responses) as mock_embed,
        patch("app.services.embedding.time.sleep") as mock_sleep,
    ):
        vectors = service.embed_texts(["Nội dung retry transient"])

    assert len(vectors) == 1
    assert mock_embed.call_count == 3
    assert mock_sleep.call_args_list == [call(2.0), call(4.0)]


def test_embed_texts_preserves_window_start_across_spaced_batches():
    """Các batch thường cách nhau theo thời gian không được đẩy lùi _window_start gây ngủ thừa ở giây 60."""
    mock_vector = [0.03] * settings.QDRANT_VECTOR_SIZE
    service = EmbeddingService(rpm_limit=50, tpm_limit=100000)
    clock = iter([0.0, 30.0, 60.0])

    def _fake_embed(**kwargs):
        return {"embedding": [mock_vector] * len(kwargs["content"])}

    with (
        patch("app.services.embedding.genai.embed_content", side_effect=_fake_embed) as mock_embed,
        patch("app.services.embedding.time.monotonic", side_effect=clock),
        patch("app.services.embedding.time.sleep") as mock_sleep,
    ):
        for _ in range(3):
            service.embed_texts(["chunk ngan" for _ in range(20)], batch_size=20)

    assert mock_embed.call_count == 3
    mock_sleep.assert_not_called()


def test_embed_texts_retry_preserves_concurrent_thread_window_quota():
    """Khi luồng khác đã mở cửa sổ mới trong lúc chờ 429, _record_batch_completion phải cộng dồn thay vì ghi đè."""
    service = EmbeddingService(rpm_limit=50, tpm_limit=30000)
    service._window_start = 150.0
    service._window_count = 20
    service._window_tokens = 10000

    with patch("app.services.embedding.time.monotonic", return_value=162.0):
        service._record_batch_completion(10, 8000, was_retried=True)

    assert service._window_start == 150.0
    assert service._window_count == 30
    assert service._window_tokens == 18000


def test_embed_query_fails_fast_on_429_without_sleeping():
    """embed_query() khi gặp 429 phải ném EmbeddingError ngay thay vì ngủ 61s."""
    service = EmbeddingService(rpm_limit=50, max_retries=3)
    rate_limit_err = RuntimeError("429 Quota exceeded for minute")

    with (
        patch("app.services.embedding.genai.embed_content", side_effect=rate_limit_err) as mock_embed,
        patch("app.services.embedding.time.sleep") as mock_sleep,
        pytest.raises(EmbeddingError, match="429"),
    ):
        service.embed_query("Điều kiện tốt nghiệp?")

    assert mock_embed.call_count == 1
    mock_sleep.assert_not_called()


def test_embed_query_raises_embedding_timeout_error_without_retrying():
    """embed_query() khi bị timeout phải ném EmbeddingTimeoutError ngay không retry."""
    service = EmbeddingService(rpm_limit=0, transient_max_retries=2)

    with (
        patch(
            "app.services.embedding.genai.embed_content",
            side_effect=TimeoutError("Read timed out"),
        ) as mock_embed,
        patch("app.services.embedding.time.sleep") as mock_sleep,
        pytest.raises(EmbeddingTimeoutError, match="Read timed out"),
    ):
        service.embed_query("Học phí học kỳ này?")

    assert mock_embed.call_count == 1
    mock_sleep.assert_not_called()


def test_embed_texts_raises_embedding_timeout_error_after_transient_retries():
    """embed_texts() retry hết lượt cho lỗi timeout phải ném EmbeddingTimeoutError."""
    service = EmbeddingService(rpm_limit=0, transient_max_retries=2)
    timeout_err = RuntimeError("504 Deadline exceeded")

    with (
        patch("app.services.embedding.genai.embed_content", side_effect=timeout_err) as mock_embed,
        patch("app.services.embedding.time.sleep") as mock_sleep,
        pytest.raises(EmbeddingTimeoutError, match="Deadline exceeded"),
    ):
        service.embed_texts(["Nội dung quá hạn timeout"])

    assert mock_embed.call_count == 3
    assert mock_sleep.call_args_list == [call(2.0), call(4.0)]

