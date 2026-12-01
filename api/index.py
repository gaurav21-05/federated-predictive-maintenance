"""
Vercel Serverless Entrypoint for FastAPI Backend.
Wraps src.dashboard.app:app with sys.path resolution, safe startup diagnostics,
and path restoration when Vercel rewrites /api/(.*) -> /api/index.py?__vpath=/api/$1.
"""

import sys
import traceback
from pathlib import Path
from urllib.parse import parse_qsl, urlencode
from fastapi import FastAPI
from fastapi.responses import JSONResponse

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

try:
    from src.dashboard.app import app as _fastapi_app
except Exception as exc:  # pragma: no cover - diagnostic fallback for serverless cold-start
    _startup_trace = traceback.format_exc()
    _fastapi_app = FastAPI(title="Startup Diagnostic Fallback")

    @_fastapi_app.api_route("/{full_path:path}", methods=["GET", "POST", "PUT", "DELETE"])
    def startup_diagnostic(full_path: str = ""):
        return JSONResponse(
            status_code=500,
            content={
                "status": "startup_error",
                "error_type": type(exc).__name__,
                "error": str(exc),
                "traceback": _startup_trace,
            },
        )


class VercelRewritePathMiddleware:
    """ASGI wrapper that restores original /api/... path from __vpath query param."""

    def __init__(self, asgi_app):
        self.asgi_app = asgi_app

    async def __call__(self, scope, receive, send):
        if scope.get("type") in ("http", "websocket"):
            qs_bytes = scope.get("query_string", b"")
            if b"__vpath=" in qs_bytes:
                pairs = parse_qsl(qs_bytes.decode("utf-8", errors="ignore"), keep_blank_values=True)
                restored_path = None
                remaining = []
                for k, v in pairs:
                    if k == "__vpath" and restored_path is None:
                        restored_path = v
                    else:
                        remaining.append((k, v))
                if restored_path:
                    scope = dict(scope)
                    scope["path"] = restored_path
                    scope["raw_path"] = restored_path.encode("utf-8")
                    scope["query_string"] = urlencode(remaining).encode("utf-8")
        await self.asgi_app(scope, receive, send)


app = VercelRewritePathMiddleware(_fastapi_app)
