"""`docs/api.md` is the reference a consumer reads instead of the source.

An endpoint that exists but is undocumented is invisible; a documented endpoint
that does not exist is worse, because someone will build against it. Six real
endpoints (the video and player list/detail routes, the job history and the root
index) had drifted out of the document before this test existed.

Paths are compared with their parameter names stripped, because the document
writes `{id}` where the router writes `{video_id}` — the shape is the contract,
the parameter's spelling is not.
"""

from __future__ import annotations

import re

from api.main import app

from cricketvision.constants import PROJECT_ROOT

API_DOC = PROJECT_ROOT / "docs" / "api.md"
SYSTEM_ROUTES = PROJECT_ROOT / "api" / "routes" / "system.py"

DOCUMENTED = re.compile(r"\b(GET|POST|PATCH|PUT|DELETE|WS) (/[A-Za-z0-9/{}_-]*)")
WEBSOCKET_DECORATOR = re.compile(r"@router\.websocket\(\s*[\"']([^\"']+)[\"']")


def _shape(path: str) -> str:
    """`/api/videos/{video_id}/ball` -> `/api/videos/{}/ball`."""
    return re.sub(r"\{[^}]*\}", "{}", path.rstrip("/") or "/")


def _served() -> set[tuple[str, str]]:
    """Every endpoint the app actually serves.

    The OpenAPI schema is the authority for HTTP: this FastAPI version keeps
    included routers wrapped rather than flattening them into `app.routes`, so
    walking `app.routes` sees only four of the twenty-eight. WebSocket routes
    are absent from OpenAPI by design, so they are read from the source.
    """
    served = {
        (method.upper(), _shape(path))
        for path, operations in app.openapi()["paths"].items()
        for method in operations
        if method.lower() in {"get", "post", "patch", "put", "delete"}
    }
    source = SYSTEM_ROUTES.read_text(encoding="utf-8")
    served |= {("WS", _shape(m.group(1))) for m in WEBSOCKET_DECORATOR.finditer(source)}
    return served


def _documented() -> set[tuple[str, str]]:
    text = API_DOC.read_text(encoding="utf-8")
    return {(m.group(1), _shape(m.group(2))) for m in DOCUMENTED.finditer(text)}


def test_the_api_reference_and_the_app_are_both_non_trivial() -> None:
    # Guards against either side coming back empty and the comparisons below
    # passing vacuously.
    assert len(_documented()) > 20
    assert len(_served()) > 20
    assert ("WS", "/ws/jobs/{}") in _served()


def test_every_served_endpoint_is_documented() -> None:
    missing = sorted(_served() - _documented())
    assert not missing, "served but absent from docs/api.md: " + ", ".join(
        f"{method} {path}" for method, path in missing
    )


def test_every_documented_endpoint_is_served() -> None:
    phantom = sorted(_documented() - _served())
    assert not phantom, "documented in docs/api.md but not served: " + ", ".join(
        f"{method} {path}" for method, path in phantom
    )
