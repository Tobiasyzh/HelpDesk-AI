from uuid import UUID

from conftest import register_and_login
from fastapi.testclient import TestClient


def test_knowledge_question_returns_sources_and_history(client: TestClient) -> None:
    headers = register_and_login(client)
    response = client.post(
        "/api/v1/chat",
        headers=headers,
        json={"question": "VPN 连接不上并提示证书过期，应该怎么办？"},
    )
    assert response.status_code == 200, response.text
    payload = response.json()
    assert payload["route"] == "knowledge"
    assert payload["sources"]
    assert any(source["source"] == "IT-SOP-001" for source in payload["sources"])
    assert "资料" in payload["answer"]
    assert payload["active_agent"] == "knowledge_agent"
    assert [item["agent"] for item in payload["agent_steps"]] == [
        "supervisor",
        "query_planner_agent",
        "knowledge_agent",
        "knowledge_agent",
    ]
    assert not any(item["model_used"] for item in payload["agent_steps"])
    UUID(payload["trace_id"])

    history = client.get(f"/api/v1/threads/{payload['thread_id']}/messages", headers=headers)
    assert history.status_code == 200
    assert [message["role"] for message in history.json()] == ["user", "assistant"]


def test_thread_isolation(client: TestClient) -> None:
    alice_headers = register_and_login(client, "alice", "password123")
    bob_headers = register_and_login(client, "bob", "password123")

    response = client.post("/api/v1/chat", headers=alice_headers, json={"question": "你好"})
    thread_id = response.json()["thread_id"]

    denied = client.get(f"/api/v1/threads/{thread_id}/messages", headers=bob_headers)
    assert denied.status_code == 403

    reused = client.post(
        "/api/v1/chat",
        headers=bob_headers,
        json={"question": "你好", "thread_id": thread_id},
    )
    assert reused.status_code == 403


def test_stream_protocol(client: TestClient) -> None:
    headers = register_and_login(client)
    response = client.post(
        "/api/v1/chat/stream", headers=headers, json={"question": "账号密码有什么要求？"}
    )
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert "event: metadata" in response.text
    assert "event: token" in response.text
    assert "event: done" in response.text


def test_follow_up_question_uses_same_thread_context(client: TestClient) -> None:
    headers = register_and_login(client)
    first = client.post(
        "/api/v1/chat",
        headers=headers,
        json={"question": "VPN提示证书过期应该怎么办？"},
    )
    assert first.status_code == 200, first.text

    follow_up = client.post(
        "/api/v1/chat",
        headers=headers,
        json={"question": "那应该联系哪个部门？", "thread_id": first.json()["thread_id"]},
    )
    assert follow_up.status_code == 200, follow_up.text
    payload = follow_up.json()
    assert payload["route"] == "knowledge"
    assert any(source["source"] == "IT-SOP-001" for source in payload["sources"])
    assert payload["agent_steps"][0]["agent"] == "conversation_context"
    assert "follow_up" in payload["agent_steps"][0]["detail"]


def test_follow_up_can_create_ticket_from_previous_issue(client: TestClient) -> None:
    headers = register_and_login(client)
    first = client.post(
        "/api/v1/chat",
        headers=headers,
        json={"question": "VPN提示证书过期应该怎么办？"},
    )
    assert first.status_code == 200, first.text

    follow_up = client.post(
        "/api/v1/chat",
        headers=headers,
        json={"question": "还是不行，帮我创建工单", "thread_id": first.json()["thread_id"]},
    )
    assert follow_up.status_code == 200, follow_up.text
    payload = follow_up.json()
    assert payload["route"] == "ticket"
    assert payload["requires_approval"] is True
    assert payload["approval"]["category"] == "NETWORK"
    assert payload["approval"]["assigned_team"] == "NETWORK_TEAM"
    assert payload["agent_steps"][0]["agent"] == "conversation_context"


def test_user_can_recall_questions_from_current_thread(client: TestClient) -> None:
    headers = register_and_login(client)
    first = client.post(
        "/api/v1/chat",
        headers=headers,
        json={"question": "VPN提示证书过期应该怎么办？"},
    )
    assert first.status_code == 200, first.text

    recalled = client.post(
        "/api/v1/chat",
        headers=headers,
        json={"question": "请问我之前问过什么内容？", "thread_id": first.json()["thread_id"]},
    )
    assert recalled.status_code == 200, recalled.text
    payload = recalled.json()
    assert payload["route"] == "history"
    assert payload["requires_approval"] is False
    assert "VPN提示证书过期应该怎么办" in payload["answer"]
    assert payload["active_agent"] == "history_recall"
    assert payload["agent_steps"][-1]["action"] == "recall_thread_history"


def test_similar_question_selects_relevant_thread_history(client: TestClient) -> None:
    headers = register_and_login(client)
    first = client.post(
        "/api/v1/chat",
        headers=headers,
        json={"question": "VPN提示证书过期应该怎么办？"},
    )
    assert first.status_code == 200, first.text

    related = client.post(
        "/api/v1/chat",
        headers=headers,
        json={"question": "VPN证书过期该怎么处理？", "thread_id": first.json()["thread_id"]},
    )
    assert related.status_code == 200, related.text
    payload = related.json()
    assert payload["route"] == "knowledge"
    assert payload["agent_steps"][0]["agent"] == "conversation_context"
    assert "follow_up" in payload["agent_steps"][0]["detail"]
    assert "选取 2 条相关消息" in payload["agent_steps"][0]["detail"]


def test_new_topic_does_not_reuse_unrelated_history(client: TestClient) -> None:
    headers = register_and_login(client)
    first = client.post(
        "/api/v1/chat",
        headers=headers,
        json={"question": "VPN提示证书过期应该怎么办？"},
    )
    assert first.status_code == 200, first.text

    new_topic = client.post(
        "/api/v1/chat",
        headers=headers,
        json={"question": "公司账号密码有什么要求？", "thread_id": first.json()["thread_id"]},
    )
    assert new_topic.status_code == 200, new_topic.text
    payload = new_topic.json()
    assert payload["route"] == "knowledge"
    assert any(source["source"] == "SEC-POLICY-002" for source in payload["sources"])
    assert "new_topic" in payload["agent_steps"][0]["detail"]
    assert "选取 0 条相关消息" in payload["agent_steps"][0]["detail"]


def test_out_of_scope_question_does_not_enter_rag_or_ticket(client: TestClient) -> None:
    headers = register_and_login(client)
    response = client.post(
        "/api/v1/chat", headers=headers, json={"question": "你是什么模型？"}
    )
    assert response.status_code == 200, response.text
    payload = response.json()
    assert payload["route"] == "out_of_scope"
    assert payload["active_agent"] == "out_of_scope"
    assert payload["requires_approval"] is False
    assert payload["sources"] == []
