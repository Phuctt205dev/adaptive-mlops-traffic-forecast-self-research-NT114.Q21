"""Process logging: text for people, JSON for log collectors, with the request id.

``LOG_FORMAT=json`` prints one JSON object per line (``time``, ``level``, ``logger``,
``message``, ``request_id`` and ``exception`` when present); ``text`` (default) prints a
readable line. ``LOG_LEVEL`` sets the root level (default INFO).
"""
import contextvars
import json
import logging
import sys
from datetime import UTC, datetime

request_id_var: contextvars.ContextVar[str | None] = contextvars.ContextVar("request_id", default=None)

_HANDLER_NAME = "traffic-api"


class RequestIdFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        record.request_id = request_id_var.get() or "-"
        return True


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        document = {
            "time": datetime.fromtimestamp(record.created, UTC).isoformat(timespec="milliseconds"),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            "request_id": getattr(record, "request_id", None) if getattr(record, "request_id", "-") != "-" else None,
        }
        if record.exc_info:
            document["exception"] = self.formatException(record.exc_info)
        return json.dumps(document, ensure_ascii=False, default=str)


TEXT_FORMAT = "%(asctime)s %(levelname)s %(name)s [%(request_id)s] %(message)s"


def configure_logging(log_format: str | None = None, level: str | None = None) -> None:
    """Install one stderr handler on the root logger (idempotent).

    stderr, like uvicorn: stdout stays free for the JSON that CLI checks and deploy
    probes print and parse.
    """
    if log_format is None or level is None:
        from backend.app.core.config import get_settings

        settings = get_settings()
        log_format = log_format or settings.log_format
        level = level or settings.log_level
    root = logging.getLogger()
    for handler in list(root.handlers):
        if handler.get_name() == _HANDLER_NAME:
            root.removeHandler(handler)
    handler = logging.StreamHandler(sys.stderr)
    handler.set_name(_HANDLER_NAME)
    handler.addFilter(RequestIdFilter())
    handler.setFormatter(JsonFormatter() if log_format == "json" else logging.Formatter(TEXT_FORMAT))
    root.addHandler(handler)
    root.setLevel(str(level).upper())
    # Per-request client chatter (the API logs its own request line).
    for noisy in ("httpx", "httpcore", "botocore", "urllib3"):
        logging.getLogger(noisy).setLevel(max(logging.WARNING, root.level))
