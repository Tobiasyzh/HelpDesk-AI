from conftest import login, register_and_login
from fastapi.testclient import TestClient


def test_health_and_seed_documents(client: TestClient) -> None:
    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"
    assert health.json()["documents"] == 3
    assert health.json()["chunks"] >= 3


def test_registration_login_and_role_permissions(client: TestClient) -> None:
    employee_headers = register_and_login(client)

    me = client.get("/api/v1/users/me", headers=employee_headers)
    assert me.status_code == 200
    assert me.json()["role"] == "employee"

    forbidden = client.post(
        "/api/v1/documents",
        headers=employee_headers,
        json={
            "title": "员工不应创建的文档",
            "source": "TEST",
            "content": "这是一个长度足够但普通员工没有权限创建的测试文档内容。",
        },
    )
    assert forbidden.status_code == 403

    admin_headers = login(client, "admin", "admin123")
    created = client.post(
        "/api/v1/documents",
        headers=admin_headers,
        json={
            "title": "打印机处理手册",
            "source": "IT-SOP-PRINT",
            "content": "打印机离线时先确认电源与网络指示灯，然后清理打印队列并重新连接。",
        },
    )
    assert created.status_code == 201

    documents = client.get("/api/v1/documents", headers=employee_headers)
    assert documents.status_code == 200
    assert any(item["title"] == "打印机处理手册" for item in documents.json())


def test_duplicate_user_and_bad_password(client: TestClient) -> None:
    register_and_login(client, "alice", "password123")
    duplicate = client.post(
        "/api/v1/auth/register",
        json={"username": "ALICE", "password": "another-password"},
    )
    assert duplicate.status_code == 409

    denied = client.post(
        "/api/v1/auth/login", json={"username": "alice", "password": "wrong-password"}
    )
    assert denied.status_code == 401
