from conftest import login, register_and_login
from fastapi.testclient import TestClient


def create_ticket_draft(client: TestClient, headers: dict[str, str]) -> dict:
    response = client.post(
        "/api/v1/chat",
        headers=headers,
        json={"question": "创建工单：VPN证书过期，整个研发组无法办公"},
    )
    assert response.status_code == 200, response.text
    payload = response.json()
    assert payload["route"] == "ticket"
    assert payload["requires_approval"] is True
    assert payload["approval"]["priority"] == "HIGH"
    assert payload["active_agent"] == "ticket_triage_agent"
    assert payload["approval"]["category"] == "NETWORK"
    assert payload["approval"]["impact"] == "TEAM"
    assert payload["approval"]["assigned_team"] == "NETWORK_TEAM"
    assert [item["agent"] for item in payload["agent_steps"]] == [
        "supervisor",
        "ticket_agent",
        "ticket_triage_agent",
    ]
    return payload


def test_ticket_human_approval_and_admin_lifecycle(client: TestClient) -> None:
    employee_headers = register_and_login(client)
    draft = create_ticket_draft(client, employee_headers)
    ticket_id = draft["approval"]["ticket_id"]

    tickets = client.get("/api/v1/tickets", headers=employee_headers)
    assert tickets.json()[0]["status"] == "DRAFT"

    approved = client.post(
        f"/api/v1/tickets/{ticket_id}/decision",
        headers=employee_headers,
        json={"approved": True, "reason": "信息正确，请提交"},
    )
    assert approved.status_code == 200, approved.text
    assert "OPEN" in approved.json()["answer"]
    assert [item["agent"] for item in approved.json()["agent_steps"]][-2:] == [
        "human_approval",
        "workflow",
    ]

    repeated = client.post(
        f"/api/v1/tickets/{ticket_id}/decision",
        headers=employee_headers,
        json={"approved": True},
    )
    assert repeated.status_code == 409

    admin_headers = login(client, "admin", "admin123")
    for next_status in ("PROCESSING", "RESOLVED", "CLOSED"):
        changed = client.patch(
            f"/api/v1/tickets/{ticket_id}/status",
            headers=admin_headers,
            json={"status": next_status, "reason": f"进入{next_status}"},
        )
        assert changed.status_code == 200, changed.text
        assert changed.json()["status"] == next_status

    invalid = client.patch(
        f"/api/v1/tickets/{ticket_id}/status",
        headers=admin_headers,
        json={"status": "PROCESSING"},
    )
    assert invalid.status_code == 409

    audit = client.get("/api/v1/audit", headers=admin_headers)
    assert audit.status_code == 200
    actions = {entry["action"] for entry in audit.json()}
    assert {"ticket.draft", "ticket.triage", "ticket.open", "ticket.closed"} <= actions


def test_ticket_can_be_cancelled_and_is_private(client: TestClient) -> None:
    owner_headers = register_and_login(client, "owner", "password123")
    other_headers = register_and_login(client, "other", "password123")
    draft = create_ticket_draft(client, owner_headers)
    ticket_id = draft["approval"]["ticket_id"]

    denied = client.post(
        f"/api/v1/tickets/{ticket_id}/decision",
        headers=other_headers,
        json={"approved": False},
    )
    assert denied.status_code == 403

    cancelled = client.post(
        f"/api/v1/tickets/{ticket_id}/decision",
        headers=owner_headers,
        json={"approved": False, "reason": "暂不需要"},
    )
    assert cancelled.status_code == 200
    assert "已取消" in cancelled.json()["answer"]

    other_tickets = client.get("/api/v1/tickets", headers=other_headers)
    assert other_tickets.json() == []
