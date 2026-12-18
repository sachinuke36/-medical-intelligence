"""
Structured logging with correlation IDs and context propagation.
"""

import json
import logging
import sys
import uuid
from contextvars import ContextVar
from dataclasses import dataclass, field, asdict
from datetime import datetime
from typing import Any, Optional


# =============================================================================
# Request Context
# =============================================================================

@dataclass
class RequestContext:
    """Context for request tracking across components."""

    request_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    correlation_id: Optional[str] = None
    session_id: Optional[str] = None
    user_id: Optional[str] = None
    client_ip: Optional[str] = None
    user_agent: Optional[str] = None
    path: Optional[str] = None
    method: Optional[str] = None
    start_time: datetime = field(default_factory=datetime.utcnow)
    extra: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        """Convert context to dictionary."""
        data = asdict(self)
        data["start_time"] = self.start_time.isoformat()
        return {k: v for k, v in data.items() if v is not None}


# Context variable for request tracking
_request_context: ContextVar[Optional[RequestContext]] = ContextVar(
    "request_context", default=None
)


def set_request_context(context: RequestContext) -> None:
    """Set the current request context."""
    _request_context.set(context)


def get_request_context() -> Optional[RequestContext]:
    """Get the current request context."""
    return _request_context.get()


def clear_request_context() -> None:
    """Clear the current request context."""
    _request_context.set(None)


# =============================================================================
# Structured Logger
# =============================================================================

class StructuredFormatter(logging.Formatter):
    """JSON formatter for structured logging."""

    def __init__(
        self,
        include_context: bool = True,
        include_stack_trace: bool = True,
    ):
        super().__init__()
        self.include_context = include_context
        self.include_stack_trace = include_stack_trace

    def format(self, record: logging.LogRecord) -> str:
        """Format log record as JSON."""
        log_data = {
            "timestamp": datetime.utcnow().isoformat() + "Z",
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            "module": record.module,
            "function": record.funcName,
            "line": record.lineno,
        }

        # Add request context if available
        if self.include_context:
            context = get_request_context()
            if context:
                log_data["request_id"] = context.request_id
                if context.correlation_id:
                    log_data["correlation_id"] = context.correlation_id
                if context.session_id:
                    log_data["session_id"] = context.session_id
                if context.user_id:
                    log_data["user_id"] = context.user_id

        # Add extra fields from record
        if hasattr(record, "extra_fields"):
            log_data.update(record.extra_fields)

        # Add exception info
        if record.exc_info and self.include_stack_trace:
            log_data["exception"] = self.formatException(record.exc_info)

        return json.dumps(log_data, default=str)


class StructuredLogger:
    """
    Structured logger with context awareness.

    Provides JSON-formatted logging with automatic context propagation.
    """

    def __init__(
        self,
        name: str,
        level: int = logging.INFO,
        json_output: bool = True,
    ):
        self.logger = logging.getLogger(name)
        self.logger.setLevel(level)
        self.json_output = json_output

        # Remove existing handlers
        self.logger.handlers = []

        # Create handler
        handler = logging.StreamHandler(sys.stdout)
        handler.setLevel(level)

        if json_output:
            handler.setFormatter(StructuredFormatter())
        else:
            handler.setFormatter(logging.Formatter(
                "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
            ))

        self.logger.addHandler(handler)
        self.logger.propagate = False

    def _log(
        self,
        level: int,
        message: str,
        **kwargs: Any,
    ) -> None:
        """Log with extra fields."""
        extra = {"extra_fields": kwargs} if kwargs else {}
        self.logger.log(level, message, extra=extra)

    def debug(self, message: str, **kwargs: Any) -> None:
        """Log debug message."""
        self._log(logging.DEBUG, message, **kwargs)

    def info(self, message: str, **kwargs: Any) -> None:
        """Log info message."""
        self._log(logging.INFO, message, **kwargs)

    def warning(self, message: str, **kwargs: Any) -> None:
        """Log warning message."""
        self._log(logging.WARNING, message, **kwargs)

    def error(self, message: str, **kwargs: Any) -> None:
        """Log error message."""
        self._log(logging.ERROR, message, **kwargs)

    def critical(self, message: str, **kwargs: Any) -> None:
        """Log critical message."""
        self._log(logging.CRITICAL, message, **kwargs)

    def exception(self, message: str, **kwargs: Any) -> None:
        """Log exception with traceback."""
        self.logger.exception(message, extra={"extra_fields": kwargs})

    def with_context(self, **context: Any) -> "BoundLogger":
        """Create logger bound to specific context."""
        return BoundLogger(self, context)


class BoundLogger:
    """Logger bound to specific context values."""

    def __init__(self, logger: StructuredLogger, context: dict):
        self._logger = logger
        self._context = context

    def debug(self, message: str, **kwargs: Any) -> None:
        self._logger.debug(message, **{**self._context, **kwargs})

    def info(self, message: str, **kwargs: Any) -> None:
        self._logger.info(message, **{**self._context, **kwargs})

    def warning(self, message: str, **kwargs: Any) -> None:
        self._logger.warning(message, **{**self._context, **kwargs})

    def error(self, message: str, **kwargs: Any) -> None:
        self._logger.error(message, **{**self._context, **kwargs})

    def critical(self, message: str, **kwargs: Any) -> None:
        self._logger.critical(message, **{**self._context, **kwargs})

    def exception(self, message: str, **kwargs: Any) -> None:
        self._logger.exception(message, **{**self._context, **kwargs})


# =============================================================================
# Logger Factory
# =============================================================================

_loggers: dict[str, StructuredLogger] = {}


def get_structured_logger(
    name: str,
    level: int = logging.INFO,
    json_output: bool = True,
) -> StructuredLogger:
    """Get or create a structured logger."""
    if name not in _loggers:
        _loggers[name] = StructuredLogger(name, level, json_output)
    return _loggers[name]
