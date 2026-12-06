import inspect
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient

from app.core.config import settings
from app.main import app, health_check


def test_health_check_route_is_sync_function():
    """GET /health dùng def thường để kiểm tra Qdrant trong threadpool không chặn event loop."""
    assert not inspect.iscoroutinefunction(health_check)


def test_health_check_returns_ok_when_qdrant_connected():
    """Khi Qdrant kết nối được, /health trả status='ok' và phản ánh đúng trạng thái collection_ready."""
    client = TestClient(app)

    mock_qdrant_ready = MagicMock()
    mock_qdrant_ready.collection_exists.return_value = True
    with patch("app.main.get_qdrant_client", return_value=mock_qdrant_ready):
        res_ready = client.get("/health")

    assert res_ready.status_code == 200
    assert res_ready.json() == {
        "status": "ok",
        "qdrant": "connected",
        "collection_ready": True,
    }
    mock_qdrant_ready.collection_exists.assert_called_once_with(
        settings.QDRANT_COLLECTION
    )

    mock_qdrant_empty = MagicMock()
    mock_qdrant_empty.collection_exists.return_value = False
    with patch("app.main.get_qdrant_client", return_value=mock_qdrant_empty):
        res_empty = client.get("/health")

    assert res_empty.status_code == 200
    assert res_empty.json() == {
        "status": "ok",
        "qdrant": "connected",
        "collection_ready": False,
    }


def test_health_check_returns_degraded_when_qdrant_unreachable():
    """Khi Qdrant mất kết nối hoặc collection_exists lỗi, /health vẫn trả HTTP 200 với status='degraded'."""
    client = TestClient(app)

    with patch(
        "app.main.get_qdrant_client",
        side_effect=RuntimeError("Qdrant connection refused"),
    ):
        res_conn_err = client.get("/health")

    assert res_conn_err.status_code == 200
    assert res_conn_err.json() == {
        "status": "degraded",
        "qdrant": "unreachable",
        "collection_ready": False,
    }

    mock_qdrant_err = MagicMock()
    mock_qdrant_err.collection_exists.side_effect = TimeoutError("Qdrant timeout")
    with patch("app.main.get_qdrant_client", return_value=mock_qdrant_err):
        res_exists_err = client.get("/health")

    assert res_exists_err.status_code == 200
    assert res_exists_err.json() == {
        "status": "degraded",
        "qdrant": "unreachable",
        "collection_ready": False,
    }
