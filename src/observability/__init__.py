"""
Observability module for Medical Intelligence.

Provides structured logging, metrics collection, and distributed tracing.
"""

from src.observability.logging import (
    StructuredLogger,
    get_structured_logger,
    RequestContext,
    set_request_context,
    get_request_context,
    clear_request_context,
)
from src.observability.metrics import (
    MetricsCollector,
    get_metrics_collector,
    Counter,
    Histogram,
    Gauge,
)
from src.observability.tracing import (
    Tracer,
    Span,
    get_tracer,
    trace,
)

__all__ = [
    # Logging
    "StructuredLogger",
    "get_structured_logger",
    "RequestContext",
    "set_request_context",
    "get_request_context",
    "clear_request_context",
    # Metrics
    "MetricsCollector",
    "get_metrics_collector",
    "Counter",
    "Histogram",
    "Gauge",
    # Tracing
    "Tracer",
    "Span",
    "get_tracer",
    "trace",
]
