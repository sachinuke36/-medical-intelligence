"""
FastAPI application for Medical Intelligence API.
"""

from contextlib import asynccontextmanager
from typing import Optional
import uuid

from fastapi import FastAPI, WebSocket, Depends
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from config.logging_config import get_logger
from config.settings import get_settings
from src.api.routes import health_router, query_router, session_router
from src.api.middleware import (
    RequestLoggingMiddleware,
    ErrorHandlingMiddleware,
    MetricsMiddleware,
    metrics_middleware,
)
from src.api.dependencies import get_container, get_supervisor
from src.api.websocket import handle_websocket_query

logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Application lifespan handler.

    Handles startup and shutdown events.
    """
    # Startup
    logger.info("Starting Medical Intelligence API")

    # Initialize services
    try:
        container = get_container()
        # Pre-initialize supervisor
        _ = container.supervisor
        logger.info("Services initialized successfully")
    except Exception as e:
        logger.error(f"Failed to initialize services: {e}")
        # Continue anyway - services will be initialized on first request

    yield

    # Shutdown
    logger.info("Shutting down Medical Intelligence API")


def create_app(
    title: str = "Medical Intelligence API",
    description: str = None,
    version: str = "1.0.0",
) -> FastAPI:
    """
    Create and configure the FastAPI application.

    Args:
        title: API title
        description: API description
        version: API version

    Returns:
        Configured FastAPI application
    """
    if description is None:
        description = """
Medical Intelligence API provides AI-powered medical information assistance.

## Features

* **Multi-Agent System**: Specialized agents for different medical queries
* **Drug Information**: Indications, mechanism of action, pharmacology
* **Drug Safety**: Interactions, adverse effects, contraindications
* **Clinical Decision Support**: Dosing, treatment recommendations
* **Conversation Memory**: Maintains context across queries

## Important Notice

This API is for **informational purposes only** and should not be considered
medical advice. Always consult a qualified healthcare provider for medical decisions.
"""

    app = FastAPI(
        title=title,
        description=description,
        version=version,
        lifespan=lifespan,
        docs_url="/docs",
        redoc_url="/redoc",
        openapi_url="/openapi.json",
    )

    # Configure CORS
    settings = get_settings()
    app.add_middleware(
        CORSMiddleware,
        allow_origins=getattr(settings, 'cors_origins', ["*"]),
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Add custom middleware
    global metrics_middleware
    metrics_middleware = MetricsMiddleware(app)

    app.add_middleware(RequestLoggingMiddleware)
    app.add_middleware(ErrorHandlingMiddleware)

    # Include routers
    app.include_router(health_router)
    app.include_router(query_router)
    app.include_router(session_router)

    # Root endpoint
    @app.get("/", tags=["Root"])
    async def root():
        """API root endpoint."""
        return {
            "name": title,
            "version": version,
            "docs": "/docs",
            "health": "/health",
        }

    # WebSocket endpoint
    @app.websocket("/ws/{client_id}")
    async def websocket_endpoint(
        websocket: WebSocket,
        client_id: str,
        supervisor=Depends(get_supervisor),
    ):
        """
        WebSocket endpoint for streaming queries.

        Connect with a unique client_id and send queries in the format:
        {"type": "query", "query": "What is metformin?", "session_id": "optional"}
        """
        await handle_websocket_query(websocket, client_id, supervisor)

    # Custom exception handlers
    @app.exception_handler(ValueError)
    async def value_error_handler(request, exc):
        return JSONResponse(
            status_code=400,
            content={
                "error": "ValidationError",
                "message": str(exc),
            },
        )

    @app.exception_handler(Exception)
    async def general_exception_handler(request, exc):
        logger.exception("Unhandled exception")
        return JSONResponse(
            status_code=500,
            content={
                "error": "InternalServerError",
                "message": "An unexpected error occurred",
            },
        )

    logger.info(f"Created FastAPI app: {title} v{version}")

    return app


# Create default app instance
app = create_app()


# CLI entry point
def run_server(
    host: str = "0.0.0.0",
    port: int = 8000,
    reload: bool = False,
):
    """
    Run the API server.

    Args:
        host: Host to bind to
        port: Port to bind to
        reload: Enable auto-reload for development
    """
    import uvicorn

    uvicorn.run(
        "src.api.main:app",
        host=host,
        port=port,
        reload=reload,
        log_level="info",
    )


if __name__ == "__main__":
    run_server(reload=True)
