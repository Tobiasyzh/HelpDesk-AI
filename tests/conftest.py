from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from enterprise_knowledge_agent.api import create_app
from enterprise_knowledge_agent.config import Settings


@pytest.fixture
def client(tmp_path: Path) -> Iterator[TestClient]:
    settings = Settings(
        _env_file=None,
        environment="test",
        secret_key="test-secret-that-is-not-used-in-production",
        database_path=tmp_path / "business.db",
        checkpoint_path=tmp_path / "checkpoints.db",
        admin_username="admin",
        admin_password="admin123",
        chat_provider="demo",
        embedding_provider="hash",
        seed_documents=True,
    )
    with TestClient(create_app(settings)) as test_client:
        yield test_client


def login(client: TestClient, username: str, password: str) -> dict[str, str]:
    response = client.post("/api/v1/auth/login", json={"username": username, "password": password})
    assert response.status_code == 200, response.text
    return {"Authorization": f"Bearer {response.json()['access_token']}"}


def register_and_login(
    client: TestClient, username: str = "employee", password: str = "password123"
) -> dict[str, str]:
    response = client.post(
        "/api/v1/auth/register", json={"username": username, "password": password}
    )
    assert response.status_code == 201, response.text
    return login(client, username, password)
