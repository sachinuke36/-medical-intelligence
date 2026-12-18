"""
Tests for observability module.
"""

import pytest
from datetime import datetime
from unittest.mock import patch

from src.observability.logging import (
    StructuredLogger,
    get_structured_logger,
    RequestContext,
    set_request_context,
    get_request_context,
    clear_request_context,
)
from src.observability.metrics import (
    Counter,
    Gauge,
    Histogram,
    MetricsCollector,
    get_metrics_collector,
)
from src.observability.tracing import (
    Span,
    Tracer,
    get_tracer,
    trace,
    get_current_span,
)


# =============================================================================
# Logging Tests
# =============================================================================

class TestRequestContext:
    """Tests for request context."""

    def test_request_context_creation(self):
        """Test creating request context."""
        context = RequestContext(
            session_id="session-123",
            user_id="user-456",
            path="/api/query",
            method="POST",
        )

        assert context.request_id is not None
        assert context.session_id == "session-123"
        assert context.user_id == "user-456"
        assert context.path == "/api/query"

    def test_request_context_to_dict(self):
        """Test context serialization."""
        context = RequestContext(session_id="test")
        data = context.to_dict()

        assert "request_id" in data
        assert "session_id" in data
        assert "start_time" in data

    def test_set_and_get_context(self):
        """Test context variable operations."""
        context = RequestContext(session_id="test-session")
        set_request_context(context)

        retrieved = get_request_context()
        assert retrieved is not None
        assert retrieved.session_id == "test-session"

        clear_request_context()
        assert get_request_context() is None


class TestStructuredLogger:
    """Tests for structured logger."""

    def test_logger_creation(self):
        """Test creating structured logger."""
        logger = StructuredLogger("test", json_output=False)
        assert logger is not None

    def test_logger_singleton(self):
        """Test logger singleton behavior."""
        logger1 = get_structured_logger("singleton_test")
        logger2 = get_structured_logger("singleton_test")
        assert logger1 is logger2

    def test_logger_with_context(self):
        """Test bound logger."""
        logger = StructuredLogger("test", json_output=False)
        bound = logger.with_context(component="test_component")

        assert bound is not None
        # Should not raise
        bound.info("Test message")

    @patch("sys.stdout")
    def test_logger_levels(self, mock_stdout):
        """Test all log levels."""
        logger = StructuredLogger("test_levels", json_output=False)

        # Should not raise
        logger.debug("Debug message")
        logger.info("Info message")
        logger.warning("Warning message")
        logger.error("Error message")
        logger.critical("Critical message")


# =============================================================================
# Metrics Tests
# =============================================================================

class TestCounter:
    """Tests for counter metric."""

    def test_counter_increment(self):
        """Test counter increment."""
        counter = Counter(name="test_counter", description="Test")
        counter.inc()
        counter.inc(2)

        assert counter.get() == 3

    def test_counter_with_labels(self):
        """Test counter with labels."""
        counter = Counter(
            name="test_counter_labels",
            description="Test",
            labels=["method", "status"],
        )

        counter.inc(method="GET", status="200")
        counter.inc(2, method="POST", status="201")

        assert counter.get(method="GET", status="200") == 1
        assert counter.get(method="POST", status="201") == 2

    def test_counter_collect(self):
        """Test counter collection."""
        counter = Counter(name="test", description="Test")
        counter.inc(5)

        data = counter.collect()
        assert data["name"] == "test"
        assert data["type"] == "counter"
        assert len(data["values"]) > 0


class TestGauge:
    """Tests for gauge metric."""

    def test_gauge_set(self):
        """Test gauge set."""
        gauge = Gauge(name="test_gauge", description="Test")
        gauge.set(42)

        assert gauge.get() == 42

    def test_gauge_inc_dec(self):
        """Test gauge increment and decrement."""
        gauge = Gauge(name="test_gauge", description="Test")

        gauge.inc(10)
        assert gauge.get() == 10

        gauge.dec(3)
        assert gauge.get() == 7

    def test_gauge_with_labels(self):
        """Test gauge with labels."""
        gauge = Gauge(
            name="test_gauge_labels",
            description="Test",
            labels=["instance"],
        )

        gauge.set(100, instance="server1")
        gauge.set(200, instance="server2")

        assert gauge.get(instance="server1") == 100
        assert gauge.get(instance="server2") == 200


class TestHistogram:
    """Tests for histogram metric."""

    def test_histogram_observe(self):
        """Test histogram observe."""
        histogram = Histogram(name="test_histogram", description="Test")

        histogram.observe(0.1)
        histogram.observe(0.5)
        histogram.observe(1.0)

        data = histogram.collect()
        assert data["values"][0]["count"] == 3

    def test_histogram_timer(self):
        """Test histogram timer."""
        histogram = Histogram(name="test_timer", description="Test")

        with histogram.time():
            pass  # Simulated work

        data = histogram.collect()
        assert data["values"][0]["count"] == 1

    def test_histogram_quantiles(self):
        """Test histogram quantile calculation."""
        histogram = Histogram(name="test_quantiles", description="Test")

        for i in range(100):
            histogram.observe(i / 100)

        data = histogram.collect()
        quantiles = data["values"][0]["quantiles"]

        assert "0.5" in quantiles
        assert "0.95" in quantiles
        assert "0.99" in quantiles


class TestMetricsCollector:
    """Tests for metrics collector."""

    def test_collector_creation(self):
        """Test collector creation."""
        collector = MetricsCollector(prefix="test")
        assert collector is not None

    def test_collector_default_metrics(self):
        """Test default metrics registration."""
        collector = MetricsCollector(prefix="test")

        assert collector.get("requests_total") is not None
        assert collector.get("request_duration_seconds") is not None
        assert collector.get("queries_total") is not None

    def test_collector_register_custom(self):
        """Test custom metric registration."""
        collector = MetricsCollector(prefix="test")

        custom_counter = Counter(name="custom", description="Custom metric")
        collector.register(custom_counter)

        assert collector.get("custom") is not None

    def test_collector_collect_all(self):
        """Test collecting all metrics."""
        collector = MetricsCollector(prefix="test")

        # Increment some metrics
        requests = collector.counter("requests_total")
        if requests:
            requests.inc(method="GET", endpoint="/test", status="200")

        data = collector.collect_all()
        assert len(data) > 0

    def test_prometheus_format(self):
        """Test Prometheus format export."""
        collector = MetricsCollector(prefix="test")

        requests = collector.counter("requests_total")
        if requests:
            requests.inc(method="GET", endpoint="/api", status="200")

        output = collector.to_prometheus_format()
        assert "test_requests_total" in output
        assert "# HELP" in output
        assert "# TYPE" in output

    def test_global_collector(self):
        """Test global collector singleton."""
        collector1 = get_metrics_collector()
        collector2 = get_metrics_collector()
        assert collector1 is collector2


# =============================================================================
# Tracing Tests
# =============================================================================

class TestSpan:
    """Tests for span."""

    def test_span_creation(self):
        """Test span creation."""
        span = Span(
            trace_id="trace-123",
            span_id="span-456",
            name="test_operation",
        )

        assert span.trace_id == "trace-123"
        assert span.span_id == "span-456"
        assert span.name == "test_operation"

    def test_span_attributes(self):
        """Test span attributes."""
        span = Span(trace_id="t", span_id="s", name="test")
        span.set_attribute("key", "value")

        assert span.attributes["key"] == "value"

    def test_span_events(self):
        """Test span events."""
        span = Span(trace_id="t", span_id="s", name="test")
        span.add_event("event_name", {"detail": "info"})

        assert len(span.events) == 1
        assert span.events[0]["name"] == "event_name"

    def test_span_status(self):
        """Test span status."""
        span = Span(trace_id="t", span_id="s", name="test")
        span.set_status("error", "Something went wrong")

        assert span.status == "error"
        assert span.attributes["status_description"] == "Something went wrong"

    def test_span_duration(self):
        """Test span duration calculation."""
        span = Span(trace_id="t", span_id="s", name="test")

        # Duration should be 0 before end
        assert span.duration_ms == 0

        span.end()
        assert span.duration_ms >= 0

    def test_span_to_dict(self):
        """Test span serialization."""
        span = Span(trace_id="t", span_id="s", name="test")
        span.set_attribute("key", "value")
        span.end()

        data = span.to_dict()
        assert "trace_id" in data
        assert "span_id" in data
        assert "duration_ms" in data
        assert "attributes" in data


class TestTracer:
    """Tests for tracer."""

    def test_tracer_creation(self):
        """Test tracer creation."""
        tracer = Tracer(service_name="test-service")
        assert tracer.service_name == "test-service"

    def test_tracer_start_span(self):
        """Test starting a span."""
        tracer = Tracer()
        span = tracer.start_span("operation")

        assert span is not None
        assert span.name == "operation"
        assert span.trace_id is not None

    def test_tracer_parent_span(self):
        """Test parent-child span relationship."""
        tracer = Tracer()
        parent = tracer.start_span("parent")
        child = tracer.start_span("child", parent=parent)

        assert child.parent_span_id == parent.span_id
        assert child.trace_id == parent.trace_id

    def test_tracer_context_manager(self):
        """Test tracer context manager."""
        tracer = Tracer()

        with tracer.trace("operation") as span:
            span.set_attribute("test", "value")

        # Span should be ended after context
        assert len(tracer.get_spans()) == 1

    def test_tracer_error_handling(self):
        """Test tracer error handling in context."""
        tracer = Tracer()

        try:
            with tracer.trace("failing_operation"):
                raise ValueError("Test error")
        except ValueError:
            pass

        spans = tracer.get_spans()
        assert len(spans) == 1
        assert spans[0].status == "error"

    def test_global_tracer(self):
        """Test global tracer singleton."""
        tracer1 = get_tracer()
        tracer2 = get_tracer()
        assert tracer1 is tracer2


class TestTraceDecorator:
    """Tests for trace decorator."""

    def test_trace_sync_function(self):
        """Test tracing sync function."""
        tracer = get_tracer()
        tracer.clear_spans()

        @trace(name="test_function")
        def my_function():
            return 42

        result = my_function()
        assert result == 42
        assert len(tracer.get_spans()) == 1

    @pytest.mark.asyncio
    async def test_trace_async_function(self):
        """Test tracing async function."""
        tracer = get_tracer()
        tracer.clear_spans()

        @trace(name="async_function")
        async def my_async_function():
            return "async result"

        result = await my_async_function()
        assert result == "async result"
        assert len(tracer.get_spans()) == 1

    def test_trace_with_error(self):
        """Test tracing function with error."""
        tracer = get_tracer()
        tracer.clear_spans()

        @trace(name="failing_function")
        def failing_function():
            raise RuntimeError("Intentional error")

        with pytest.raises(RuntimeError):
            failing_function()

        spans = tracer.get_spans()
        assert len(spans) == 1
        assert spans[0].status == "error"


# =============================================================================
# Integration Tests
# =============================================================================

class TestObservabilityIntegration:
    """Integration tests for observability components."""

    def test_logging_with_metrics(self):
        """Test logging and metrics together."""
        logger = get_structured_logger("integration_test")
        collector = get_metrics_collector()

        # Log and count
        logger.info("Test operation", operation="test")

        counter = collector.counter("queries_total")
        if counter:
            counter.inc(route="test", status="success")

        # Should not raise
        data = collector.collect_all()
        assert len(data) > 0

    def test_tracing_with_metrics(self):
        """Test tracing and metrics together."""
        tracer = get_tracer()
        tracer.clear_spans()
        collector = get_metrics_collector()

        with tracer.trace("measured_operation") as span:
            # Record metric during trace
            histogram = collector.histogram("query_duration_seconds")
            if histogram:
                histogram.observe(0.123, route="test")

            span.set_attribute("measured", True)

        spans = tracer.get_spans()
        assert len(spans) == 1
        assert spans[0].attributes.get("measured") is True
