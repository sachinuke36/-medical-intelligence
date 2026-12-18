"""
FastAPI REST API for Medical Intelligence.

Provides HTTP endpoints for:
- Query processing
- Session management
- Health checks
- WebSocket streaming
"""

from src.api.main import create_app, app
from src.api.models import (
    QueryRequest,
    QueryResponse,
    SessionResponse,
    HealthResponse,
    ErrorResponse,
)

__all__ = [
    "create_app",
    "app",
    "QueryRequest",
    "QueryResponse",
    "SessionResponse",
    "HealthResponse",
    "ErrorResponse",
]
