"""Security middleware -- HTTP security headers and request guards."""

from __future__ import annotations

from typing import Any

__all__ = ["SECURITY_HEADERS", "create_security_middleware"]


def create_security_middleware() -> Any:
    """Create a FastAPI middleware that adds security headers.

    Returns a middleware class/callable, or None if FastAPI is not available.

    Headers added:
    - X-Content-Type-Options: nosniff
    - X-Frame-Options: DENY
    - X-XSS-Protection: 1; mode=block
    - Strict-Transport-Security: max-age=31536000; includeSubDomains
    - Referrer-Policy: strict-origin-when-cross-origin
    - Permissions-Policy: camera=(), microphone=(), geolocation=()

    OPTIONS requests are passed through without headers so that
    CORS preflight is not blocked.
    """
    try:
        from starlette.middleware.base import BaseHTTPMiddleware
        from starlette.requests import Request
        from starlette.responses import Response
    except ImportError:
        return None

    class SecurityHeadersMiddleware(BaseHTTPMiddleware):
        async def dispatch(self, request: Request, call_next: Any) -> Response:
            # Let CORS preflight requests pass through without
            # security headers that would conflict with CORS.
            if request.method == "OPTIONS":
                return await call_next(request)

            response = await call_next(request)
            response.headers["X-Content-Type-Options"] = "nosniff"
            response.headers["X-XSS-Protection"] = "1; mode=block"
            response.headers["Strict-Transport-Security"] = (
                "max-age=31536000; includeSubDomains"
            )
            response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
            # microphone=(self): the chat UI records voice input from this same
            # origin. An empty allowlist blocked its own feature.
            response.headers["Permissions-Policy"] = (
                "camera=(), microphone=(self), geolocation=()"
            )
            if request.url.path.startswith("/sentinel/"):
                # The humanoid HUD iframe loads three.js and a GLB model from
                # jsDelivr, and is embedded by the HUD on the loopback host's
                # other name (127.0.0.1 <-> localhost). frame-ancestors replaces
                # X-Frame-Options here so that framing stays local-only.
                response.headers["Content-Security-Policy"] = (
                    "default-src 'self' 'unsafe-inline' 'unsafe-eval' data: blob:; "
                    "script-src 'self' 'unsafe-inline' 'unsafe-eval' https://cdn.jsdelivr.net; "
                    "connect-src 'self' https://cdn.jsdelivr.net; "
                    "img-src 'self' data: blob: https://cdn.jsdelivr.net; "
                    "media-src 'self' blob:; "
                    "frame-ancestors 'self' http://localhost:* http://127.0.0.1:*"
                )
            else:
                response.headers["X-Frame-Options"] = "DENY"
                # media-src blob: lets the UI play synthesized speech, which arrives
                # as a blob URL; default-src alone refused it. frame-src allows the
                # local Sentinel (humanoid) iframe on the loopback host's other name.
                response.headers["Content-Security-Policy"] = (
                    "default-src 'self' 'unsafe-inline' 'unsafe-eval'; "
                    "media-src 'self' blob:; "
                    "frame-src 'self' http://localhost:* http://127.0.0.1:*; "
                    "frame-ancestors 'self'"
                )
            return response

    return SecurityHeadersMiddleware


# Also export the header values as constants for testing
SECURITY_HEADERS = {
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "X-XSS-Protection": "1; mode=block",
    "Strict-Transport-Security": "max-age=31536000; includeSubDomains",
    "Referrer-Policy": "strict-origin-when-cross-origin",
    "Permissions-Policy": "camera=(), microphone=(self), geolocation=()",
    "Content-Security-Policy": (
        "default-src 'self' 'unsafe-inline' 'unsafe-eval'; "
        "media-src 'self' blob:; "
        "frame-src 'self' http://localhost:* http://127.0.0.1:*; "
        "frame-ancestors 'self'"
    ),
}
