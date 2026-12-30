import pytest

from enterprise_knowledge_agent.security import (
    InvalidTokenError,
    create_access_token,
    decode_access_token,
    hash_password,
    verify_password,
)


def test_password_hash_is_salted_and_verifiable() -> None:
    first = hash_password("password123")
    second = hash_password("password123")
    assert first != second
    assert verify_password("password123", first)
    assert not verify_password("wrong-password", first)


def test_tampered_token_is_rejected() -> None:
    user = {"id": "user-1", "username": "alice", "role": "employee"}
    token, _ = create_access_token(user, "secret", expires_minutes=10)
    assert decode_access_token(token, "secret")["sub"] == "user-1"

    replacement = "a" if token[-1] != "a" else "b"
    with pytest.raises(InvalidTokenError):
        decode_access_token(token[:-1] + replacement, "secret")
