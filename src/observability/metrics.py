"""
Metrics collection for Prometheus integration.
"""

import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional
from functools import wraps
from threading import Lock


# =============================================================================
# Metric Types
# =============================================================================

@dataclass
class Counter:
    """
    Monotonically increasing counter.

    Use for counting events like requests, errors, etc.
    """

    name: str
    description: str
    labels: List[str] = field(default_factory=list)
    _values: Dict[tuple, float] = field(default_factory=dict)
    _lock: Lock = field(default_factory=Lock)

    def inc(self, value: float = 1.0, **labels: str) -> None:
        """Increment counter."""
        label_key = tuple(sorted(labels.items()))
        with self._lock:
            self._values[label_key] = self._values.get(label_key, 0) + value

    def get(self, **labels: str) -> float:
        """Get current value."""
        label_key = tuple(sorted(labels.items()))
        return self._values.get(label_key, 0)

    def collect(self) -> Dict[str, Any]:
        """Collect metric data."""
        return {
            "name": self.name,
            "type": "counter",
            "description": self.description,
            "values": [
                {"labels": dict(k), "value": v}
                for k, v in self._values.items()
            ],
        }


@dataclass
class Gauge:
    """
    Metric that can go up and down.

    Use for values like temperature, concurrent requests, etc.
    """

    name: str
    description: str
    labels: List[str] = field(default_factory=list)
    _values: Dict[tuple, float] = field(default_factory=dict)
    _lock: Lock = field(default_factory=Lock)

    def set(self, value: float, **labels: str) -> None:
        """Set gauge value."""
        label_key = tuple(sorted(labels.items()))
        with self._lock:
            self._values[label_key] = value

    def inc(self, value: float = 1.0, **labels: str) -> None:
        """Increment gauge."""
        label_key = tuple(sorted(labels.items()))
        with self._lock:
            self._values[label_key] = self._values.get(label_key, 0) + value

    def dec(self, value: float = 1.0, **labels: str) -> None:
        """Decrement gauge."""
        label_key = tuple(sorted(labels.items()))
        with self._lock:
            self._values[label_key] = self._values.get(label_key, 0) - value

    def get(self, **labels: str) -> float:
        """Get current value."""
        label_key = tuple(sorted(labels.items()))
        return self._values.get(label_key, 0)

    def collect(self) -> Dict[str, Any]:
        """Collect metric data."""
        return {
            "name": self.name,
            "type": "gauge",
            "description": self.description,
            "values": [
                {"labels": dict(k), "value": v}
                for k, v in self._values.items()
            ],
        }


@dataclass
class Histogram:
    """
    Tracks value distributions.

    Use for tracking request durations, response sizes, etc.
    """

    name: str
    description: str
    buckets: List[float] = field(
        default_factory=lambda: [0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0]
    )
    labels: List[str] = field(default_factory=list)
    _observations: Dict[tuple, List[float]] = field(default_factory=dict)
    _lock: Lock = field(default_factory=Lock)

    def observe(self, value: float, **labels: str) -> None:
        """Record an observation."""
        label_key = tuple(sorted(labels.items()))
        with self._lock:
            if label_key not in self._observations:
                self._observations[label_key] = []
            self._observations[label_key].append(value)

    def time(self, **labels: str) -> "Timer":
        """Return a timer context manager."""
        return Timer(self, labels)

    def _calculate_buckets(self, observations: List[float]) -> Dict[str, int]:
        """Calculate bucket counts."""
        result = {}
        for bucket in self.buckets:
            count = sum(1 for obs in observations if obs <= bucket)
            result[f"le_{bucket}"] = count
        result["le_+Inf"] = len(observations)
        return result

    def _calculate_quantiles(
        self, observations: List[float]
    ) -> Dict[str, float]:
        """Calculate quantiles."""
        if not observations:
            return {}

        sorted_obs = sorted(observations)
        n = len(sorted_obs)

        quantiles = {
            "0.5": sorted_obs[int(n * 0.5)] if n > 0 else 0,
            "0.9": sorted_obs[int(n * 0.9)] if n > 0 else 0,
            "0.95": sorted_obs[int(n * 0.95)] if n > 0 else 0,
            "0.99": sorted_obs[int(n * 0.99)] if n > 0 else 0,
        }
        return quantiles

    def collect(self) -> Dict[str, Any]:
        """Collect metric data."""
        values = []
        for label_key, observations in self._observations.items():
            if observations:
                values.append({
                    "labels": dict(label_key),
                    "count": len(observations),
                    "sum": sum(observations),
                    "buckets": self._calculate_buckets(observations),
                    "quantiles": self._calculate_quantiles(observations),
                })

        return {
            "name": self.name,
            "type": "histogram",
            "description": self.description,
            "values": values,
        }


class Timer:
    """Context manager for timing operations."""

    def __init__(self, histogram: Histogram, labels: dict):
        self.histogram = histogram
        self.labels = labels
        self.start_time: Optional[float] = None

    def __enter__(self) -> "Timer":
        self.start_time = time.perf_counter()
        return self

    def __exit__(self, *args) -> None:
        if self.start_time is not None:
            duration = time.perf_counter() - self.start_time
            self.histogram.observe(duration, **self.labels)


# =============================================================================
# Metrics Collector
# =============================================================================

class MetricsCollector:
    """
    Central metrics collector and registry.

    Manages all application metrics and provides collection for export.
    """

    def __init__(self, prefix: str = "medical_intelligence"):
        self.prefix = prefix
        self._metrics: Dict[str, Any] = {}
        self._lock = Lock()

        # Register default metrics
        self._register_default_metrics()

    def _register_default_metrics(self) -> None:
        """Register default application metrics."""
        self.register(Counter(
            name="requests_total",
            description="Total number of requests",
            labels=["method", "endpoint", "status"],
        ))

        self.register(Histogram(
            name="request_duration_seconds",
            description="Request duration in seconds",
            labels=["method", "endpoint"],
            buckets=[0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0],
        ))

        self.register(Counter(
            name="queries_total",
            description="Total number of queries processed",
            labels=["route", "status"],
        ))

        self.register(Histogram(
            name="query_duration_seconds",
            description="Query processing duration in seconds",
            labels=["route"],
        ))

        self.register(Gauge(
            name="active_sessions",
            description="Number of active sessions",
        ))

        self.register(Gauge(
            name="active_websocket_connections",
            description="Number of active WebSocket connections",
        ))

        self.register(Counter(
            name="llm_requests_total",
            description="Total LLM API requests",
            labels=["model", "status"],
        ))

        self.register(Histogram(
            name="llm_request_duration_seconds",
            description="LLM request duration",
            labels=["model"],
        ))

        self.register(Counter(
            name="retrieval_requests_total",
            description="Total retrieval requests",
            labels=["type", "status"],
        ))

        self.register(Histogram(
            name="retrieval_duration_seconds",
            description="Retrieval duration in seconds",
            labels=["type"],
        ))

        self.register(Counter(
            name="guardrail_triggers_total",
            description="Total guardrail trigger events",
            labels=["type", "action"],
        ))

        self.register(Counter(
            name="errors_total",
            description="Total errors",
            labels=["type", "component"],
        ))

    def register(self, metric: Any) -> None:
        """Register a metric."""
        full_name = f"{self.prefix}_{metric.name}"
        with self._lock:
            self._metrics[full_name] = metric

    def get(self, name: str) -> Optional[Any]:
        """Get a registered metric."""
        full_name = f"{self.prefix}_{name}"
        return self._metrics.get(full_name)

    def counter(self, name: str) -> Optional[Counter]:
        """Get a counter metric."""
        return self.get(name)

    def histogram(self, name: str) -> Optional[Histogram]:
        """Get a histogram metric."""
        return self.get(name)

    def gauge(self, name: str) -> Optional[Gauge]:
        """Get a gauge metric."""
        return self.get(name)

    def collect_all(self) -> Dict[str, Any]:
        """Collect all metrics."""
        return {
            name: metric.collect()
            for name, metric in self._metrics.items()
        }

    def to_prometheus_format(self) -> str:
        """Export metrics in Prometheus text format."""
        lines = []

        for name, metric in self._metrics.items():
            data = metric.collect()
            metric_type = data["type"]

            # Add HELP and TYPE
            lines.append(f"# HELP {name} {data['description']}")
            lines.append(f"# TYPE {name} {metric_type}")

            for value_data in data.get("values", []):
                labels = value_data.get("labels", {})
                label_str = ",".join(f'{k}="{v}"' for k, v in labels.items())
                label_part = f"{{{label_str}}}" if label_str else ""

                if metric_type == "histogram":
                    # Export histogram buckets
                    for bucket_name, count in value_data.get("buckets", {}).items():
                        bucket_label = bucket_name.replace("le_", "")
                        full_labels = f'{{{label_str}{"," if label_str else ""}le="{bucket_label}"}}'
                        lines.append(f"{name}_bucket{full_labels} {count}")

                    lines.append(f"{name}_sum{label_part} {value_data.get('sum', 0)}")
                    lines.append(f"{name}_count{label_part} {value_data.get('count', 0)}")
                else:
                    value = value_data.get("value", 0)
                    lines.append(f"{name}{label_part} {value}")

            lines.append("")

        return "\n".join(lines)


# =============================================================================
# Global Metrics Instance
# =============================================================================

_metrics_collector: Optional[MetricsCollector] = None


def get_metrics_collector() -> MetricsCollector:
    """Get or create the global metrics collector."""
    global _metrics_collector
    if _metrics_collector is None:
        _metrics_collector = MetricsCollector()
    return _metrics_collector


# =============================================================================
# Decorators
# =============================================================================

def timed(metric_name: str, **extra_labels: str) -> Callable:
    """Decorator to time function execution."""
    def decorator(func: Callable) -> Callable:
        @wraps(func)
        async def async_wrapper(*args, **kwargs):
            collector = get_metrics_collector()
            histogram = collector.histogram(metric_name)
            if histogram:
                with histogram.time(**extra_labels):
                    return await func(*args, **kwargs)
            return await func(*args, **kwargs)

        @wraps(func)
        def sync_wrapper(*args, **kwargs):
            collector = get_metrics_collector()
            histogram = collector.histogram(metric_name)
            if histogram:
                with histogram.time(**extra_labels):
                    return func(*args, **kwargs)
            return func(*args, **kwargs)

        import asyncio
        if asyncio.iscoroutinefunction(func):
            return async_wrapper
        return sync_wrapper

    return decorator


def counted(metric_name: str, **extra_labels: str) -> Callable:
    """Decorator to count function calls."""
    def decorator(func: Callable) -> Callable:
        @wraps(func)
        async def async_wrapper(*args, **kwargs):
            collector = get_metrics_collector()
            counter = collector.counter(metric_name)
            if counter:
                counter.inc(**extra_labels)
            return await func(*args, **kwargs)

        @wraps(func)
        def sync_wrapper(*args, **kwargs):
            collector = get_metrics_collector()
            counter = collector.counter(metric_name)
            if counter:
                counter.inc(**extra_labels)
            return func(*args, **kwargs)

        import asyncio
        if asyncio.iscoroutinefunction(func):
            return async_wrapper
        return sync_wrapper

    return decorator
