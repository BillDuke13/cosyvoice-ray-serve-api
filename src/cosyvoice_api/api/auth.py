"""Optional Bearer API key authentication dependency."""

from __future__ import annotations

import secrets
from collections.abc import Callable

from fastapi import Depends, HTTPException, Request, WebSocket, status


def _token_matches(candidate: str, allowed_keys: frozenset[str]) -> bool:
    return any(secrets.compare_digest(candidate, key) for key in allowed_keys)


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


def verify_websocket_auth(websocket: WebSocket, allowed_keys: frozenset[str]) -> bool:
    """Validate optional Bearer header or ``api_key`` query param for WebSocket clients."""
    if not allowed_keys:
        return True
    token = extract_bearer_token(websocket.headers.get("authorization"))
    if token is None:
        token = websocket.query_params.get("api_key")
    return token is not None and _token_matches(token, allowed_keys)


__all__ = ["Depends", "build_auth_dependency", "extract_bearer_token", "verify_websocket_auth"]
