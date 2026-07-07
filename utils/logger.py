"""
utils/logger.py

PURPOSE:
    Structured logging utility for all modules.
    Every module uses this — never uses print() in production code.
    Logs to both console and file.
    Includes fallback event logging for tracking degradation.

FIX v1.1:
    - Protected against LogRecord reserved key conflicts
    - All extra keys now prefixed with ctx_ internally to avoid collision
    - Caller can still use any key name freely

USAGE:
    from utils.logger import get_logger
    logger = get_logger(__name__)
    logger.info("message", extra={"source_file": "report.pdf"})
"""

import logging
import sys
import time
from datetime import datetime
from pathlib import Path
from contextlib import contextmanager

# ---------------------------------------------------------------------------
# IMPORT CONFIG SAFELY
# ---------------------------------------------------------------------------
try:
    from config import config
    LOG_FILE = config.LOG_FILE
    LOG_LEVEL = config.LOG_LEVEL
except Exception:
    LOG_FILE = Path("logs/financial_analyzer.log")
    LOG_LEVEL = "INFO"


# ---------------------------------------------------------------------------
# RESERVED LogRecord KEYS — never use these in extra={}
# ---------------------------------------------------------------------------
_RESERVED_LOG_KEYS = frozenset({
    "name", "msg", "args", "levelname", "levelno",
    "pathname", "filename", "module", "exc_info",
    "exc_text", "stack_info", "lineno", "funcName",
    "created", "msecs", "relativeCreated", "thread",
    "threadName", "processName", "process", "message",
    "taskName", "asctime",
})


# ---------------------------------------------------------------------------
# CUSTOM FORMATTER
# ---------------------------------------------------------------------------
class StructuredFormatter(logging.Formatter):
    """
    Formats log records as structured lines.
    Format: [TIMESTAMP] [LEVEL] [MODULE] message | key=value key=value

    Safely skips reserved LogRecord keys when building extra output.
    """

    def format(self, record: logging.LogRecord) -> str:
        timestamp = datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S UTC")
        level = record.levelname
        module = record.name
        message = record.getMessage()

        # Collect extra fields — skip reserved keys and private attrs
        extra_parts = []
        for key, value in record.__dict__.items():
            if key in _RESERVED_LOG_KEYS:
                continue
            if key.startswith("_"):
                continue
            extra_parts.append(f"{key}={value}")

        extra_str = " | " + " ".join(extra_parts) if extra_parts else ""

        # Exception info
        exc_str = ""
        if record.exc_info:
            exc_str = f"\n  EXCEPTION: {self.formatException(record.exc_info)}"

        return (
            f"[{timestamp}] [{level:<8}] [{module}] "
            f"{message}{extra_str}{exc_str}"
        )


# ---------------------------------------------------------------------------
# SAFE EXTRA BUILDER
# Renames any reserved keys by prefixing with ctx_
# ---------------------------------------------------------------------------
def safe_extra(**kwargs) -> dict:
    """
    Build a safe extra dict for logger calls.
    Automatically renames reserved keys by adding ctx_ prefix.

    Usage:
        logger.info("msg", extra=safe_extra(module="mymod", page=5))
        # 'module' becomes 'ctx_module' to avoid LogRecord conflict

    Args:
        **kwargs: Any key-value pairs to log

    Returns:
        Dict safe to pass as extra={}
    """
    result = {}
    for key, value in kwargs.items():
        if key in _RESERVED_LOG_KEYS:
            result[f"ctx_{key}"] = value
        else:
            result[key] = value
    return result


# ---------------------------------------------------------------------------
# FALLBACK EVENT LOGGER
# ---------------------------------------------------------------------------
class FallbackLogger:
    """
    Dedicated logger for fallback events.
    Ensures every degradation is clearly visible in logs.
    """

    def __init__(self, logger: logging.Logger):
        self._logger = logger

    def log_fallback(
        self,
        component: str,
        primary: str,
        fallback: str,
        reason: str,
        quality_impact: str = "unknown"
    ) -> None:
        """
        Log a fallback event with full context.

        Args:
            component: Which component fell back (e.g., 'VectorStore')
            primary: What was attempted first (e.g., 'Qdrant')
            fallback: What is being used instead (e.g., 'ChromaDB')
            reason: Why fallback triggered
            quality_impact: Impact on result quality
        """
        self._logger.warning(
            "FALLBACK TRIGGERED",
            extra=safe_extra(
                component=component,
                primary_failed=primary,
                fallback_used=fallback,
                reason=reason,
                quality_impact=quality_impact,
            )
        )

    def log_degraded_mode(self, mode: str, reason: str) -> None:
        """Log when system enters a fully degraded mode."""
        self._logger.error(
            f"DEGRADED MODE ACTIVE: {mode}",
            extra=safe_extra(
                degraded_mode=mode,
                reason=reason,
            )
        )

    def log_recovery(self, component: str, recovered_to: str) -> None:
        """Log when system recovers from fallback."""
        self._logger.info(
            f"RECOVERY: {component} recovered",
            extra=safe_extra(
                component=component,
                recovered_to=recovered_to,
            )
        )


# ---------------------------------------------------------------------------
# LOGGER FACTORY
# ---------------------------------------------------------------------------
_loggers: dict = {}


def get_logger(name: str) -> logging.Logger:
    """
    Get or create a structured logger for a module.

    Args:
        name: Module name — always pass __name__

    Returns:
        Configured logger instance

    Usage:
        logger = get_logger(__name__)
        logger.info("processing started", extra=safe_extra(source_file="report.pdf"))
    """
    if name in _loggers:
        return _loggers[name]

    logger = logging.getLogger(name)

    # Avoid duplicate handlers
    if logger.handlers:
        _loggers[name] = logger
        return logger

    level = getattr(logging, LOG_LEVEL.upper(), logging.INFO)
    logger.setLevel(level)

    formatter = StructuredFormatter()

    # Console handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(level)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    # File handler
    try:
        LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(str(LOG_FILE), encoding="utf-8")
        file_handler.setLevel(level)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    except Exception as e:
        logger.warning(f"Could not create log file handler: {e}")

    # Prevent propagation to root logger
    logger.propagate = False

    _loggers[name] = logger
    return logger


def get_fallback_logger(name: str) -> FallbackLogger:
    """
    Get a FallbackLogger for tracking degradation events.

    Usage:
        fb = get_fallback_logger(__name__)
        fb.log_fallback("VectorStore", "Qdrant", "ChromaDB", "timeout", "minimal")
    """
    return FallbackLogger(get_logger(name))


# ---------------------------------------------------------------------------
# LATENCY CONTEXT MANAGER
# ---------------------------------------------------------------------------
@contextmanager
def log_latency(logger: logging.Logger, operation: str):
    """
    Context manager to log operation latency.

    Usage:
        with log_latency(logger, "vector_retrieval"):
            results = vector_store.search(query)
    """
    start = time.time()
    try:
        yield
    finally:
        elapsed_ms = (time.time() - start) * 1000
        logger.info(
            f"LATENCY: {operation}",
            extra=safe_extra(
                operation=operation,
                latency_ms=round(elapsed_ms, 2),
            )
        )

