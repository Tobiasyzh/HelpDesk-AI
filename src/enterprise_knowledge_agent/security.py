import base64
import hashlib
import hmac
import json
import secrets
from datetime import UTC, datetime, timedelta
from typing import Any


class InvalidTokenError(ValueError):
    pass


def hash_password(password: str, *, iterations: int = 210_000) -> str:
    if len(password) < 8:
        raise ValueError("密码至少需要8个字符")
    salt = secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode(), salt, iterations)
    return f"pbkdf2_sha256${iterations}${salt.hex()}${digest.hex()}"


def verify_password(password: str, encoded: str) -> bool:
    try:
        algorithm, raw_iterations, salt_hex, digest_hex = encoded.split("$", 3)
        if algorithm != "pbkdf2_sha256":
            return False
        digest = hashlib.pbkdf2_hmac(
            "sha256", password.encode(), bytes.fromhex(salt_hex), int(raw_iterations)
        )
        return hmac.compare_digest(digest.hex(), digest_hex)
    except (TypeError, ValueError):
        return False


def _encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode()


def _decode(value: str) -> bytes:
    return base64.urlsafe_b64decode(value + "=" * (-len(value) % 4))


def create_access_token(
    user: dict[str, Any], secret_key: str, expires_minutes: int
) -> tuple[str, datetime]:
    expires_at = datetime.now(UTC) + timedelta(minutes=expires_minutes)
    payload = {
        "sub": user["id"],
        "username": user["username"],
        "role": user["role"],
        "exp": int(expires_at.timestamp()),
    }
    encoded_payload = _encode(json.dumps(payload, separators=(",", ":")).encode())
    signature = _encode(
        hmac.new(secret_key.encode(), encoded_payload.encode(), hashlib.sha256).digest()
    )
    return f"{encoded_payload}.{signature}", expires_at


def decode_access_token(token: str, secret_key: str) -> dict[str, Any]:
    try:
        encoded_payload, provided_signature = token.split(".", 1)
        expected_signature = _encode(
            hmac.new(secret_key.encode(), encoded_payload.encode(), hashlib.sha256).digest()
        )
        if not hmac.compare_digest(provided_signature, expected_signature):
            raise InvalidTokenError("令牌签名无效")
        payload = json.loads(_decode(encoded_payload))
        if int(payload["exp"]) <= int(datetime.now(UTC).timestamp()):
            raise InvalidTokenError("令牌已过期")
        return payload
    except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
        if isinstance(exc, InvalidTokenError):
            raise
        raise InvalidTokenError("令牌格式无效") from exc
