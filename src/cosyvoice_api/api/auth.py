"""Optional Bearer API key authentication and WebSocket Origin validation."""

from __future__ import annotations

import secrets
from collections.abc import Callable
from urllib.parse import urlsplit

from fastapi import Depends, HTTPException, Request, WebSocket, status


def _token_matches(candidate: str, allowed_keys: frozenset[str]) -> bool:
    candidate_bytes = candidate.encode("utf-8")
    return any(secrets.compare_digest(candidate_bytes, key.encode("utf-8")) for key in allowed_keys)


def extract_bearer_token(authorization: str | None) -> str | None:
    if not authorization:
        return None
    scheme, _, token = authorization.strip().partition(" ")
    if scheme.lower() != "bearer" or not token.strip():
        return None
    return token.strip()


def build_auth_dependency(allowed_keys: frozenset[str]) -> Callable[[Request], None]:
    """Return a FastAPI dependency enforcing Bearer auth when ``allowed_keys`` is non-empty."""

    def _verify(request: Request) -> None:
        if not allowed_keys:
            return
        token = extract_bearer_token(request.headers.get("authorization"))
        if token is None or not _token_matches(token, allowed_keys):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid or missing Bearer API key.",
                headers={"WWW-Authenticate": "Bearer"},
            )

    return _verify


def verify_websocket_origin(websocket: WebSocket, allowed_origins: list[str]) -> bool:
    """Validate the WebSocket ``Origin`` header against configured CORS origins.

    - ``"*"`` allows all origins.
    - Non-empty allowlist requires an explicit match for browser requests sending ``Origin``.
    - Empty allowlist (``CORS_ALLOW_ORIGINS=""``) enforces same-origin against ``Host``
      (requiring ``http``/``https`` scheme, and ``https`` for direct ``wss://`` upgrades).
    """
    if "*" in allowed_origins:
        return True
    origin = websocket.headers.get("origin")
    if not origin:
        # Non-browser clients (Python/Go/CLI) typically omit the Origin header.
        return True
    if not allowed_origins:
        host = (websocket.headers.get("host") or "").strip().lower()
        if not host:
            return False
        try:
            parsed = urlsplit(origin)
        except ValueError:
            return False
        scheme = parsed.scheme.lower()
        if scheme not in {"http", "https"}:
            return False
        if websocket.url.scheme.lower() == "wss" and scheme != "https":
            return False
        return parsed.netloc.lower() == host
    return origin in allowed_origins


def verify_websocket_auth(
    websocket: WebSocket,
    allowed_keys: frozenset[str],
) -> tuple[bool, str | None]:
    """Validate Bearer header, ``Sec-WebSocket-Protocol: bearer.<key>``, or ``api_key`` query.

    Returns ``(authorized, accepted_subprotocol)``.
    """
    if not allowed_keys:
        return True, None

    token = extract_bearer_token(websocket.headers.get("authorization"))
    if token is not None and _token_matches(token, allowed_keys):
        return True, None

    proto_header = websocket.headers.get("sec-websocket-protocol", "")
    for raw_proto in proto_header.split(","):
        proto = raw_proto.strip()
        if proto.lower().startswith("bearer."):
            sub_token = proto[len("bearer.") :]
            if sub_token and _token_matches(sub_token, allowed_keys):
                return True, proto

    query_token = websocket.query_params.get("api_key")
    if query_token is not None and _token_matches(query_token, allowed_keys):
        return True, None

    return False, None


__all__ = [
    "Depends",
    "build_auth_dependency",
    "extract_bearer_token",
    "verify_websocket_auth",
    "verify_websocket_origin",
]
