"""
FastAPI middleware for logging, timing, and error handling.
"""

import time
import uuid
from typing import Callable

from fastapi import Request, Response
from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware

from config.logging_config import get_logger

logger = get_logger(__name__)


class RequestLoggingMiddleware(BaseHTTPMiddleware):
    """
    Middleware for logging requests and responses.

    Logs:
    - Request method, path, and timing
    - Response status code
    - Request ID for tracing
    """

    async def dispatch(self, request: Request, call_next: Callable) -> Response:
        # Generate request ID
        request_id = request.headers.get("X-Request-ID", str(uuid.uuid4()))

        # Store in request state
        request.state.request_id = request_id

        # Log request
        logger.info(
            "Request started",
            request_id=request_id,
            method=request.method,
            path=request.url.path,
            client=request.client.host if request.client else "unknown",
        )

        # Time the request
        start_time = time.time()

        try:
            response = await call_next(request)

            # Calculate duration
            duration_ms = (time.time() - start_time) * 1000

            # Add headers
            response.headers["X-Request-ID"] = request_id
            response.headers["X-Response-Time-Ms"] = str(int(duration_ms))

            # Log response
            logger.info(
                "Request completed",
                request_id=request_id,
                status_code=response.status_code,
                duration_ms=duration_ms,
            )

            return response

        except Exception as e:
            duration_ms = (time.time() - start_time) * 1000
            logger.error(
                "Request failed",
                request_id=request_id,
                error=str(e),
                duration_ms=duration_ms,
            )
            raise


class ErrorHandlingMiddleware(BaseHTTPMiddleware):
    """
    Global error handling middleware.

    Catches unhandled exceptions and returns proper JSON responses.
    """

    async def dispatch(self, request: Request, call_next: Callable) -> Response:
        try:
            return await call_next(request)

        except Exception as e:
            request_id = getattr(request.state, "request_id", "unknown")

            logger.exception(
                "Unhandled exception",
                request_id=request_id,
                error=str(e),
            )

            return JSONResponse(
                status_code=500,
                content={
                    "error": "InternalServerError",
                    "message": "An unexpected error occurred",
                    "request_id": request_id,
                },
                headers={"X-Request-ID": request_id},
            )


class CORSHeadersMiddleware(BaseHTTPMiddleware):
    """
    Custom CORS middleware for fine-grained control.

    For most cases, use FastAPI's built-in CORSMiddleware instead.
    """

    def __init__(
        self,
        app,
        allow_origins: list = None,
        allow_methods: list = None,
        allow_headers: list = None,
    ):
        super().__init__(app)
        self.allow_origins = allow_origins or ["*"]
        self.allow_methods = allow_methods or ["*"]
        self.allow_headers = allow_headers or ["*"]

    async def dispatch(self, request: Request, call_next: Callable) -> Response:
        # Handle preflight
        if request.method == "OPTIONS":
            return Response(
                status_code=200,
                headers={
                    "Access-Control-Allow-Origin": ", ".join(self.allow_origins),
                    "Access-Control-Allow-Methods": ", ".join(self.allow_methods),
                    "Access-Control-Allow-Headers": ", ".join(self.allow_headers),
                    "Access-Control-Max-Age": "86400",
                },
            )

        response = await call_next(request)

        # Add CORS headers
        origin = request.headers.get("origin", "*")
        if "*" in self.allow_origins or origin in self.allow_origins:
            response.headers["Access-Control-Allow-Origin"] = origin

        return response


class MetricsMiddleware(BaseHTTPMiddleware):
    """
    Middleware for collecting request metrics.

    Tracks:
    - Request counts by endpoint
    - Response times
    - Error rates
    """

    def __init__(self, app):
        super().__init__(app)
        self.request_count = 0
        self.error_count = 0
        self.total_time_ms = 0.0
        self.endpoint_counts: dict = {}
        self.start_time = time.time()

    async def dispatch(self, request: Request, call_next: Callable) -> Response:
        self.request_count += 1

        endpoint = f"{request.method} {request.url.path}"
        self.endpoint_counts[endpoint] = self.endpoint_counts.get(endpoint, 0) + 1

        start_time = time.time()

        try:
            response = await call_next(request)

            duration_ms = (time.time() - start_time) * 1000
            self.total_time_ms += duration_ms

            if response.status_code >= 400:
                self.error_count += 1

            return response

        except Exception as e:
            self.error_count += 1
            raise

    def get_metrics(self) -> dict:
        """Get current metrics."""
        uptime = time.time() - self.start_time
        avg_latency = self.total_time_ms / max(self.request_count, 1)

        return {
            "total_requests": self.request_count,
            "error_count": self.error_count,
            "error_rate": self.error_count / max(self.request_count, 1),
            "average_latency_ms": avg_latency,
            "uptime_seconds": uptime,
            "endpoints": self.endpoint_counts,
        }


# Global metrics instance
metrics_middleware: MetricsMiddleware = None


def get_metrics() -> dict:
    """Get metrics from middleware."""
    if metrics_middleware:
        return metrics_middleware.get_metrics()
    return {}
