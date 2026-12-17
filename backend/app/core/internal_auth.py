"""The single check for service-to-service calls carrying ``X-Internal-Token``.

Every internal endpoint (drift checks, training workers, lifecycle drain, region cleanup
peers) validates the token here, in constant time, so a timing difference cannot reveal
how much of a guessed token was right.
"""
import hmac

from fastapi import Header

from backend.app.core import config
from backend.app.core.errors import ApplicationError


def internal_token_matches(token: str | bytes | None, expected: str | None = None) -> bool:
    expected = config.get_settings().internal_training_token if expected is None else expected
    if not token or not expected:
        return False
    if isinstance(token, str):
        token = token.encode("utf-8")
    return hmac.compare_digest(token, expected.encode("utf-8"))


def require_internal_token(x_internal_token: str | None = Header(default=None)) -> None:
    """FastAPI dependency: 403 unless the request carries the configured internal token."""
    if not internal_token_matches(x_internal_token):
        raise ApplicationError("internal_token_invalid", "Invalid internal token.", 403)
