"""
Vercel Serverless Entrypoint for FastAPI Backend.
Wraps src.dashboard.app:app with sys.path resolution and safe startup diagnostics.
"""

import sys
import traceback
from pathlib import Path
from fastapi import FastAPI
from fastapi.responses import JSONResponse

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

try:
    from src.dashboard.app import app
except Exception as exc:  # pragma: no cover - diagnostic fallback for serverless cold-start
    _startup_trace = traceback.format_exc()
    app = FastAPI(title="Startup Diagnostic Fallback")

    @app.api_route("/{full_path:path}", methods=["GET", "POST", "PUT", "DELETE"])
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
