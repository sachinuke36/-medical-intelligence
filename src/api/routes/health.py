"""
Health check and status endpoints.
"""

from datetime import datetime

from fastapi import APIRouter, Depends

from src.api.models import HealthResponse, MetricsResponse
from src.api.dependencies import get_container, ServiceContainer
from src.api.middleware import get_metrics

router = APIRouter(prefix="/health", tags=["Health"])


@router.get(
    "",
    response_model=HealthResponse,
    summary="Health Check",
    description="Check the health status of the API and its components",
)
async def health_check(
    container: ServiceContainer = Depends(get_container),
) -> HealthResponse:
    """
    Perform health check on all system components.

    Returns:
        Health status of the API and its components
    """
    components = await container.health_check()

    # Determine overall status
    all_healthy = all(components.values())
    status = "healthy" if all_healthy else "degraded"

    return HealthResponse(
        status=status,
        version="1.0.0",
        timestamp=datetime.utcnow(),
        components=components,
    )


@router.get(
    "/live",
    summary="Liveness Probe",
    description="Kubernetes liveness probe endpoint",
)
async def liveness() -> dict:
    """
    Simple liveness check for Kubernetes.

    Returns:
        Simple OK status
    """
    return {"status": "ok"}


@router.get(
    "/ready",
    summary="Readiness Probe",
    description="Kubernetes readiness probe endpoint",
)
async def readiness(
    container: ServiceContainer = Depends(get_container),
) -> dict:
    """
    Readiness check for Kubernetes.

    Verifies that critical components are ready.

    Returns:
        Ready status and component details
    """
    components = await container.health_check()

    # Check critical components
    critical = ["supervisor", "llm"]
    all_ready = all(components.get(c, False) for c in critical)

    if not all_ready:
        return {"status": "not_ready", "components": components}

    return {"status": "ready", "components": components}


@router.get(
    "/metrics",
    response_model=MetricsResponse,
    summary="API Metrics",
    description="Get API usage metrics",
)
async def metrics() -> MetricsResponse:
    """
    Get API usage metrics.

    Returns:
        Request counts, latencies, and other metrics
    """
    metrics_data = get_metrics()

    return MetricsResponse(
        total_queries=metrics_data.get("total_requests", 0),
        active_sessions=0,  # Would come from session manager
        average_latency_ms=metrics_data.get("average_latency_ms", 0.0),
        queries_by_route=metrics_data.get("endpoints", {}),
        uptime_seconds=metrics_data.get("uptime_seconds", 0.0),
    )
