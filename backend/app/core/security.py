import base64
import hashlib
import hmac
import json
import secrets
import uuid
from datetime import UTC, datetime, timedelta
from typing import Any

from backend.app.core.config import get_settings
from backend.app.core.errors import ApplicationError


PASSWORD_ALGORITHM = "pbkdf2_sha256"
PASSWORD_ITERATIONS = 260_000
JWT_ALGORITHM = "HS256"


def _base64url_encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _base64url_decode(data: str) -> bytes:
    padding = "=" * (-len(data) % 4)
    return base64.urlsafe_b64decode(data + padding)


def hash_password(password: str) -> str:
    salt = secrets.token_hex(16)
    digest = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        salt.encode("utf-8"),
        PASSWORD_ITERATIONS,
    )
    return (
        f"{PASSWORD_ALGORITHM}${PASSWORD_ITERATIONS}${salt}$"
        f"{_base64url_encode(digest)}"
    )


def verify_password(password: str, password_hash: str) -> bool:
    try:
        algorithm, iterations, salt, expected = password_hash.split("$", 3)
        if algorithm != PASSWORD_ALGORITHM:
            return False
        digest = hashlib.pbkdf2_hmac(
            "sha256",
            password.encode("utf-8"),
            salt.encode("utf-8"),
            int(iterations),
        )
        return hmac.compare_digest(_base64url_encode(digest), expected)
    except (ValueError, TypeError):
        return False


def session_fingerprint(user) -> str:
    """Short HMAC of the account state an access token depends on.

    It changes when the password (its salted hash), the role or the activation
    changes, so tokens issued before such a change stop working. It needs no
    database column: the RKE2 delivery keeps the schema at a reviewed migration
    head and does not run migrations. Reactivating an account restores the
    previous fingerprint, so a token from before a deactivation works again once
    the account is active (it is always refused while the account is inactive).
    """
    material = f"{user.id}|{user.password_hash}|{getattr(user.role, 'value', user.role)}|{bool(user.is_active)}"
    digest = hmac.new(get_settings().auth_secret_key.encode("utf-8"), material.encode("utf-8"), hashlib.sha256)
    return _base64url_encode(digest.digest()[:16])


def create_access_token(user_id: uuid.UUID, role: str, fingerprint: str = "") -> str:
    settings = get_settings()
    now = datetime.now(UTC)
    payload: dict[str, Any] = {
        "sub": str(user_id),
        "role": role,
        # session_fingerprint(user): a password, role or activation change revokes this token.
        "sv": fingerprint,
        "iat": int(now.timestamp()),
        "exp": int(
            (now + timedelta(minutes=settings.access_token_expire_minutes)).timestamp()
        ),
    }
    header = {"alg": JWT_ALGORITHM, "typ": "JWT"}
    signing_input = ".".join(
        [
            _base64url_encode(
                json.dumps(header, separators=(",", ":")).encode("utf-8")
            ),
            _base64url_encode(
                json.dumps(payload, separators=(",", ":")).encode("utf-8")
            ),
        ]
    )
    signature = hmac.new(
        settings.auth_secret_key.encode("utf-8"),
        signing_input.encode("ascii"),
        hashlib.sha256,
    ).digest()
    return f"{signing_input}.{_base64url_encode(signature)}"


def decode_access_token(token: str) -> dict[str, Any]:
    settings = get_settings()
    try:
        header_b64, payload_b64, signature_b64 = token.split(".", 2)
        signing_input = f"{header_b64}.{payload_b64}"
        expected_signature = hmac.new(
            settings.auth_secret_key.encode("utf-8"),
            signing_input.encode("ascii"),
            hashlib.sha256,
        ).digest()
        if not hmac.compare_digest(
            _base64url_encode(expected_signature),
            signature_b64,
        ):
            raise ValueError
        header = json.loads(_base64url_decode(header_b64))
        payload = json.loads(_base64url_decode(payload_b64))
        if header.get("alg") != JWT_ALGORITHM:
            raise ValueError
        if int(payload.get("exp", 0)) < int(datetime.now(UTC).timestamp()):
            raise ApplicationError("token_expired", "Access token has expired.", 401)
        return payload
    except ApplicationError:
        raise
    except Exception as error:
        raise ApplicationError("invalid_token", "Invalid access token.", 401) from error
