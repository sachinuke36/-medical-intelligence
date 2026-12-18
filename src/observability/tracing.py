"""
Distributed tracing support.
"""

import time
import uuid
from contextvars import ContextVar
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional
from functools import wraps


# =============================================================================
# Span
# =============================================================================

@dataclass
class Span:
    """
    Represents a unit of work in a trace.

    Spans can be nested to represent parent-child relationships.
    """

    trace_id: str
    span_id: str
    name: str
    parent_span_id: Optional[str] = None
    start_time: datetime = field(default_factory=datetime.utcnow)
    end_time: Optional[datetime] = None
    status: str = "ok"
    attributes: Dict[str, Any] = field(default_factory=dict)
    events: List[Dict[str, Any]] = field(default_factory=list)

    def set_attribute(self, key: str, value: Any) -> None:
        """Set a span attribute."""
        self.attributes[key] = value

    def add_event(self, name: str, attributes: Optional[Dict[str, Any]] = None) -> None:
        """Add an event to the span."""
        self.events.append({
            "name": name,
            "timestamp": datetime.utcnow().isoformat(),
            "attributes": attributes or {},
        })

    def set_status(self, status: str, description: Optional[str] = None) -> None:
        """Set span status."""
        self.status = status
        if description:
            self.attributes["status_description"] = description

    def end(self) -> None:
        """End the span."""
        self.end_time = datetime.utcnow()

    @property
    def duration_ms(self) -> float:
        """Get span duration in milliseconds."""
        if self.end_time:
            delta = self.end_time - self.start_time
            return delta.total_seconds() * 1000
        return 0

    def to_dict(self) -> Dict[str, Any]:
        """Convert span to dictionary."""
        return {
            "trace_id": self.trace_id,
            "span_id": self.span_id,
            "parent_span_id": self.parent_span_id,
            "name": self.name,
            "start_time": self.start_time.isoformat(),
            "end_time": self.end_time.isoformat() if self.end_time else None,
            "duration_ms": self.duration_ms,
            "status": self.status,
            "attributes": self.attributes,
            "events": self.events,
        }


# =============================================================================
# Span Context
# =============================================================================

_current_span: ContextVar[Optional[Span]] = ContextVar("current_span", default=None)


def get_current_span() -> Optional[Span]:
    """Get the current active span."""
    return _current_span.get()


def set_current_span(span: Optional[Span]) -> None:
    """Set the current active span."""
    _current_span.set(span)


# =============================================================================
# Tracer
# =============================================================================

class Tracer:
    """
    Distributed tracer for creating and managing spans.

    Provides context propagation and span lifecycle management.
    """

    def __init__(self, service_name: str = "medical-intelligence"):
        self.service_name = service_name
        self._spans: List[Span] = []
        self._exporters: List[Callable[[Span], None]] = []

    def add_exporter(self, exporter: Callable[[Span], None]) -> None:
        """Add a span exporter."""
        self._exporters.append(exporter)

    def start_span(
        self,
        name: str,
        parent: Optional[Span] = None,
        attributes: Optional[Dict[str, Any]] = None,
    ) -> Span:
        """Start a new span."""
        # Get parent from context if not provided
        if parent is None:
            parent = get_current_span()

        # Generate IDs
        trace_id = parent.trace_id if parent else str(uuid.uuid4())
        span_id = str(uuid.uuid4())[:16]
        parent_span_id = parent.span_id if parent else None

        # Create span
        span = Span(
            trace_id=trace_id,
            span_id=span_id,
            name=name,
            parent_span_id=parent_span_id,
            attributes=attributes or {},
        )

        # Add service name
        span.set_attribute("service.name", self.service_name)

        return span

    def end_span(self, span: Span) -> None:
        """End a span and export it."""
        span.end()
        self._spans.append(span)

        # Export span
        for exporter in self._exporters:
            try:
                exporter(span)
            except Exception:
                pass  # Don't fail on export errors

    def trace(
        self,
        name: str,
        attributes: Optional[Dict[str, Any]] = None,
    ) -> "SpanContext":
        """Return a context manager for tracing."""
        return SpanContext(self, name, attributes)

    def get_spans(self) -> List[Span]:
        """Get all recorded spans."""
        return self._spans.copy()

    def clear_spans(self) -> None:
        """Clear recorded spans."""
        self._spans.clear()


class SpanContext:
    """Context manager for span lifecycle."""

    def __init__(
        self,
        tracer: Tracer,
        name: str,
        attributes: Optional[Dict[str, Any]] = None,
    ):
        self.tracer = tracer
        self.name = name
        self.attributes = attributes
        self.span: Optional[Span] = None
        self._previous_span: Optional[Span] = None

    def __enter__(self) -> Span:
        self.span = self.tracer.start_span(self.name, attributes=self.attributes)
        self._previous_span = get_current_span()
        set_current_span(self.span)
        return self.span

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        if self.span:
            if exc_type:
                self.span.set_status("error", str(exc_val))
                self.span.add_event("exception", {
                    "type": exc_type.__name__ if exc_type else None,
                    "message": str(exc_val),
                })
            self.tracer.end_span(self.span)

        set_current_span(self._previous_span)

    async def __aenter__(self) -> Span:
        return self.__enter__()

    async def __aexit__(self, exc_type, exc_val, exc_tb) -> None:
        self.__exit__(exc_type, exc_val, exc_tb)


# =============================================================================
# Global Tracer
# =============================================================================

_tracer: Optional[Tracer] = None


def get_tracer(service_name: str = "medical-intelligence") -> Tracer:
    """Get or create the global tracer."""
    global _tracer
    if _tracer is None:
        _tracer = Tracer(service_name)
    return _tracer


# =============================================================================
# Decorator
# =============================================================================

def trace(
    name: Optional[str] = None,
    attributes: Optional[Dict[str, Any]] = None,
) -> Callable:
    """Decorator to trace function execution."""
    def decorator(func: Callable) -> Callable:
        span_name = name or func.__qualname__

        @wraps(func)
        async def async_wrapper(*args, **kwargs):
            tracer = get_tracer()
            with tracer.trace(span_name, attributes) as span:
                span.set_attribute("function", func.__name__)
                span.set_attribute("module", func.__module__)
                try:
                    result = await func(*args, **kwargs)
                    return result
                except Exception as e:
                    span.set_status("error", str(e))
                    raise

        @wraps(func)
        def sync_wrapper(*args, **kwargs):
            tracer = get_tracer()
            with tracer.trace(span_name, attributes) as span:
                span.set_attribute("function", func.__name__)
                span.set_attribute("module", func.__module__)
                try:
                    result = func(*args, **kwargs)
                    return result
                except Exception as e:
                    span.set_status("error", str(e))
                    raise

        import asyncio
        if asyncio.iscoroutinefunction(func):
            return async_wrapper
        return sync_wrapper

    return decorator


# =============================================================================
# Console Exporter (for development)
# =============================================================================

def console_exporter(span: Span) -> None:
    """Export span to console (for development)."""
    import json
    print(json.dumps(span.to_dict(), indent=2, default=str))


# =============================================================================
# Log Exporter
# =============================================================================

def log_exporter(span: Span) -> None:
    """Export span to structured logs."""
    from src.observability.logging import get_structured_logger

    logger = get_structured_logger("tracing")
    logger.info(
        f"Span completed: {span.name}",
        trace_id=span.trace_id,
        span_id=span.span_id,
        parent_span_id=span.parent_span_id,
        duration_ms=span.duration_ms,
        status=span.status,
        **span.attributes,
    )
