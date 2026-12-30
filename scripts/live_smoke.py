"""Paid live smoke test for DeepSeek and LangSmith; never prints credentials."""

import json
import time
from uuid import UUID

from fastapi.testclient import TestClient
from langsmith.run_trees import get_cached_client

from enterprise_knowledge_agent.api import create_app
from enterprise_knowledge_agent.config import Settings


def require_success(response, label: str) -> dict:
    if response.status_code >= 400:
        raise RuntimeError(f"{label}失败：HTTP {response.status_code} {response.text}")
    return response.json()


def main() -> None:
    settings = Settings()
    if settings.chat_provider != "deepseek" or not settings.deepseek_api_key:
        raise RuntimeError("请先在.env中设置CHAT_PROVIDER=deepseek并填写DEEPSEEK_API_KEY")
    if not settings.langsmith_tracing or not settings.langsmith_api_key:
        raise RuntimeError("请先在.env中开启LANGSMITH_TRACING并填写LANGSMITH_API_KEY")

    username = f"live_{int(time.time())}"
    password = "live-test-password"
    with TestClient(create_app(settings)) as client:
        require_success(
            client.post(
                "/api/v1/auth/register",
                json={"username": username, "password": password},
            ),
            "注册",
        )
        login = require_success(
            client.post(
                "/api/v1/auth/login",
                json={"username": username, "password": password},
            ),
            "登录",
        )
        headers = {"Authorization": f"Bearer {login['access_token']}"}

        knowledge = require_success(
            client.post(
                "/api/v1/chat",
                headers=headers,
                json={"question": "VPN提示证书过期时应该怎样处理？"},
            ),
            "知识问答",
        )
        ticket = require_success(
            client.post(
                "/api/v1/chat",
                headers=headers,
                json={"question": "创建工单：研发组多人VPN证书过期，无法办公"},
            ),
            "工单草稿",
        )
        approval = require_success(
            client.post(
                f"/api/v1/tickets/{ticket['approval']['ticket_id']}/decision",
                headers=headers,
                json={"approved": True, "reason": "联网冒烟测试确认"},
            ),
            "工单审批",
        )

    tracing_client = get_cached_client()
    tracing_client.flush(timeout=15)
    trace_ids = [knowledge["trace_id"], ticket["trace_id"], approval["trace_id"]]
    traced_runs: list[str] = []
    for trace_id in trace_ids:
        run = tracing_client.read_run(UUID(trace_id))
        traced_runs.append(run.name)

    summary = {
        "deepseek": {
            "knowledge_model_calls": sum(item["model_used"] for item in knowledge["agent_steps"]),
            "ticket_model_calls": sum(item["model_used"] for item in ticket["agent_steps"]),
        },
        "multi_agent": {
            "knowledge_path": [item["agent"] for item in knowledge["agent_steps"]],
            "ticket_path": [item["agent"] for item in ticket["agent_steps"]],
            "approval_status": "OPEN" if "OPEN" in approval["answer"] else "unexpected",
        },
        "langsmith": {
            "project": settings.langsmith_project,
            "trace_ids": trace_ids,
            "root_runs": traced_runs,
        },
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
