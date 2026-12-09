"""Tests for the CORS/rate-limit/header helpers."""

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from security import (
    RateLimitMiddleware,
    SecurityHeadersMiddleware,
    get_allowed_origins,
    get_rate_limit,
)


def _app_with_middleware(requests_per_minute: int) -> FastAPI:
    app = FastAPI()
    app.add_middleware(SecurityHeadersMiddleware)
    app.add_middleware(RateLimitMiddleware, requests_per_minute=requests_per_minute)

    @app.get("/ping")
    def ping():
        return {"ok": True}

    return app


def test_security_headers_are_added_to_responses():
    with TestClient(_app_with_middleware(requests_per_minute=10)) as client:
        response = client.get("/ping")

    assert response.headers["X-Content-Type-Options"] == "nosniff"
    assert response.headers["X-Frame-Options"] == "DENY"
    assert response.headers["Referrer-Policy"] == "strict-origin-when-cross-origin"


def test_rate_limit_returns_429_once_the_window_is_full():
    with TestClient(_app_with_middleware(requests_per_minute=2)) as client:
        assert client.get("/ping").status_code == 200
        assert client.get("/ping").status_code == 200
        blocked = client.get("/ping")

    assert blocked.status_code == 429
    assert "error" in blocked.json()


def test_allowed_origins_are_read_from_the_environment(monkeypatch):
    monkeypatch.setenv(
        "STOCK_API_ALLOWED_ORIGINS", "http://localhost:3000, https://example.com"
    )
    assert get_allowed_origins() == ["http://localhost:3000", "https://example.com"]


def test_allowed_origins_default_when_unset(monkeypatch):
    monkeypatch.delenv("STOCK_API_ALLOWED_ORIGINS", raising=False)
    assert "http://localhost:3000" in get_allowed_origins()


@pytest.mark.parametrize(
    "raw,expected",
    [("45", 45), ("0", 1), ("not-a-number", 120)],
)
def test_rate_limit_setting_is_sanitised(monkeypatch, raw, expected):
    monkeypatch.setenv("STOCK_API_RATE_LIMIT_PER_MINUTE", raw)
    assert get_rate_limit() == expected
