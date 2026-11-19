"""
tests/unit/test_auth.py

API-key auth: every /api/v1/* route requires X-API-Key; public routes don't.
The protected-route list is read from the app's OpenAPI schema, so a new
/api/v1 endpoint that somehow skips the auth dependency fails these tests
automatically. (Routes registered with include_in_schema=False aren't listed.)
"""
import re

import pytest
from fastapi.testclient import TestClient

from api import main
from config.settings import settings

KEY = "correct-horse-battery-staple"


def _v1_routes() -> list[tuple[str, str]]:
    """(METHOD, concrete path) for every /api/v1 route, path params filled with dummies.

    Read from OpenAPI rather than app.routes: newer FastAPI versions keep included
    routers as a lazy internal object, so their routes don't appear in app.routes.
    """
    routes = []
    for path, operations in main.app.openapi()["paths"].items():
        if path.startswith("/api/v1/"):
            concrete = re.sub(r"\{[^}]+\}", "dummy", path)
            routes.extend((method.upper(), concrete) for method in sorted(operations))
    return routes


V1_ROUTES = _v1_routes()


@pytest.fixture
def anon(monkeypatch):
    """A client that sends no API key, against a server configured with KEY."""
    monkeypatch.setattr(settings, "API_KEY", KEY)
    return TestClient(main.app)


def test_all_expected_v1_routes_are_registered():
    paths = {p for _, p in V1_ROUTES}
    for expected in ("/api/v1/analyse", "/api/v1/results/dummy", "/api/v1/gradcam/dummy",
                     "/api/v1/runs/dummy", "/api/v1/stats"):
        assert expected in paths


@pytest.mark.parametrize(("method", "path"), V1_ROUTES)
def test_v1_route_rejects_missing_key(anon, method, path):
    resp = anon.request(method, path)
    assert resp.status_code == 401
    assert resp.headers.get("www-authenticate") == "APIKey"


@pytest.mark.parametrize(("method", "path"), V1_ROUTES)
def test_v1_route_rejects_wrong_key(anon, method, path):
    assert anon.request(method, path, headers={"X-API-Key": "wrong"}).status_code == 401


def test_key_prefix_or_different_length_is_rejected(anon):
    for bad in (KEY[:-1], KEY + "x", KEY.upper(), ""):
        assert anon.get("/api/v1/stats", headers={"X-API-Key": bad}).status_code == 401


def test_correct_key_is_accepted(anon):
    resp = anon.get("/api/v1/stats", headers={"X-API-Key": KEY})
    assert resp.status_code == 200
    assert "total_jobs" in resp.json()


def test_unconfigured_server_fails_closed(monkeypatch):
    monkeypatch.setattr(settings, "API_KEY", "")
    client = TestClient(main.app)
    for header in ({}, {"X-API-Key": ""}, {"X-API-Key": "anything"}):
        assert client.get("/api/v1/stats", headers=header).status_code == 503


@pytest.mark.parametrize("path", ["/", "/health", "/metrics", "/docs", "/openapi.json"])
def test_public_endpoints_need_no_key(anon, path):
    assert anon.get(path).status_code == 200


def test_openapi_advertises_the_api_key_scheme(anon):
    schemes = anon.get("/openapi.json").json()["components"]["securitySchemes"]
    assert any(s.get("type") == "apiKey" and s.get("in") == "header" and s.get("name") == "X-API-Key"
               for s in schemes.values())
