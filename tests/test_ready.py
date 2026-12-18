from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from app.main import app


@pytest.mark.parametrize(
    ("status", "ready", "code"),
    [("ok", True, 200), ("ok", False, 503), ("degraded", False, 503)],
)
def test_readiness(status, ready, code):
    with patch("app.main.health_check", return_value={"status": status, "collection_ready": ready}):
        client = TestClient(app)
        response = client.get("/ready")
        assert client.head("/ready").status_code == code
    assert response.status_code == code
    if code == 200:
        assert response.json()["collection_ready"] is True
