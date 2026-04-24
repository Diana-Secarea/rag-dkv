"""
Structured logging setup using structlog.

JSON mode → machine-parseable logs ready for log aggregators (Loki, ELK, etc.)
Pretty mode → human-readable output for local development

Every log record automatically carries:
  - timestamp (ISO-8601)
  - log level
  - logger name
  - request_id (injected by middleware via contextvars)
  - event message
"""
import logging
import sys
from contextvars import ContextVar

import structlog

# Context variable propagated through the async call stack.
# Middleware sets this per-request; all subsequent log calls pick it up.
request_id_ctx: ContextVar[str] = ContextVar("request_id", default="-")


def _add_request_id(
    logger: object,  # noqa: ARG001
    method: str,  # noqa: ARG001
    event_dict: dict,
) -> dict:
    event_dict["request_id"] = request_id_ctx.get()
    return event_dict


def setup_logging(log_level: str = "INFO", log_format: str = "json") -> None:
    """
    Configure structlog and the stdlib root logger.

    Must be called once at application startup before any log is emitted.
    """
    shared_processors: list = [
        structlog.stdlib.add_logger_name,
        structlog.stdlib.add_log_level,
        structlog.processors.TimeStamper(fmt="iso"),
        _add_request_id,
        structlog.processors.StackInfoRenderer(),
        structlog.processors.format_exc_info,
    ]

    if log_format == "pretty":
        renderer = structlog.dev.ConsoleRenderer(colors=True)
    else:
        renderer = structlog.processors.JSONRenderer()

    structlog.configure(
        processors=[
            *shared_processors,
            structlog.stdlib.ProcessorFormatter.wrap_for_formatter,
        ],
        wrapper_class=structlog.stdlib.BoundLogger,
        context_class=dict,
        logger_factory=structlog.stdlib.LoggerFactory(),
        cache_logger_on_first_use=True,
    )

    formatter = structlog.stdlib.ProcessorFormatter(
        processor=renderer,
        foreign_pre_chain=shared_processors,
    )

    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(formatter)

    root = logging.getLogger()
    root.handlers = [handler]
    root.setLevel(log_level)

    # Suppress noisy third-party loggers in production
    for noisy in ("httpx", "httpcore", "chromadb", "sentence_transformers", "openai", "qdrant_client"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def get_logger(name: str) -> structlog.stdlib.BoundLogger:
    return structlog.get_logger(name)
