import asyncio
from unittest.mock import MagicMock, patch

import pytest
from fastapi import HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.testclient import TestClient

from app.core.config import settings
from app.core.security import parse_cors_origins, verify_internal_api_key
from app.main import app


def test_v1_routes_allow_requests_without_key_when_requirement_disabled(monkeypatch):
    """Khi REQUIRE_INTERNAL_API_KEY=False (mặc định local), /v1/** không chặn request thiếu header."""
    monkeypatch.setattr(settings, "REQUIRE_INTERNAL_API_KEY", False)
    client = TestClient(app)

    with patch("app.api.v1.routers.chat.vector_retriever.retrieve", return_value=[]):
        res = client.post("/v1/search", json={"query": "Quy chế?", "top_k": 3})

    assert res.status_code == 200


def test_v1_routes_enforce_internal_api_key_when_enabled(monkeypatch):
    """Khi REQUIRE_INTERNAL_API_KEY=True, /v1/** đòi đúng X-Internal-Api-Key còn / và /health vẫn mở."""
    monkeypatch.setattr(settings, "REQUIRE_INTERNAL_API_KEY", True)
    monkeypatch.setattr(settings, "INTERNAL_API_KEY", "secret-123")
    client = TestClient(app)

    res_missing = client.post("/v1/search", json={"query": "Quy chế?", "top_k": 3})
    assert res_missing.status_code == 401

    res_wrong_search = client.post(
        "/v1/search",
        json={"query": "Quy chế?", "top_k": 3},
        headers={"X-Internal-Api-Key": "wrong-key"},
    )
    assert res_wrong_search.status_code == 401

    res_wrong_stats = client.get(
        "/v1/documents/collection-stats",
        headers={"X-Internal-Api-Key": "wrong-key"},
    )
    assert res_wrong_stats.status_code == 401

    with pytest.raises(HTTPException) as exc_info:
        asyncio.run(verify_internal_api_key("khóa-sai"))
    assert exc_info.value.status_code == 401

    with patch("app.api.v1.routers.chat.vector_retriever.retrieve", return_value=[]):
        res_valid = client.post(
            "/v1/search",
            json={"query": "Quy chế?", "top_k": 3},
            headers={"X-Internal-Api-Key": "secret-123"},
        )
    assert res_valid.status_code == 200

    res_root = client.get("/")
    assert res_root.status_code == 200

    mock_qdrant = MagicMock()
    mock_qdrant.collection_exists.return_value = True
    with patch("app.main.get_qdrant_client", return_value=mock_qdrant):
        res_health = client.get("/health")
    assert res_health.status_code == 200
    assert res_health.json()["status"] == "ok"


def test_v1_routes_return_503_when_internal_key_required_but_unconfigured(monkeypatch):
    """Khi bật REQUIRE_INTERNAL_API_KEY=True nhưng server thiếu INTERNAL_API_KEY, trả HTTP 503."""
    monkeypatch.setattr(settings, "REQUIRE_INTERNAL_API_KEY", True)
    monkeypatch.setattr(settings, "INTERNAL_API_KEY", "   ")
    client = TestClient(app)

    res = client.post(
        "/v1/search",
        json={"query": "Quy chế?", "top_k": 3},
        headers={"X-Internal-Api-Key": "any-key"},
    )

    assert res.status_code == 503


def test_parse_cors_origins_and_app_cors_middleware():
    """Kiểm tra tách CORS_ALLOWED_ORIGINS và xác nhận app không còn mở wildcard '*'."""
    assert parse_cors_origins("http://localhost:3000, http://localhost:8080 , , ") == [
        "http://localhost:3000",
        "http://localhost:8080",
    ]
    assert parse_cors_origins(" ,  ") == []

    cors_middlewares = [m for m in app.user_middleware if m.cls is CORSMiddleware]
    assert len(cors_middlewares) == 1
    cors_kwargs = cors_middlewares[0].kwargs
    expected_origins = parse_cors_origins(settings.CORS_ALLOWED_ORIGINS)
    assert cors_kwargs["allow_origins"] == expected_origins
    assert "*" not in cors_kwargs["allow_origins"]
    assert cors_kwargs["allow_credentials"] is True
