import asyncio
from pathlib import Path
from typing import Any

from langchain_core.language_models.fake_chat_models import (
    FakeListChatModel,
    FakeMessagesListChatModel,
)
from langchain_core.messages import AIMessage, ToolMessage

from enterprise_knowledge_agent.agent import (
    ConversationContextManager,
    KnowledgeAgent,
    QueryPlannerAgent,
    SupervisorAgent,
    TicketAgent,
    TicketTriageAgent,
)
from enterprise_knowledge_agent.answering import AnswerGenerator
from enterprise_knowledge_agent.config import Settings
from enterprise_knowledge_agent.database import Database
from enterprise_knowledge_agent.knowledge import KnowledgeBase
from enterprise_knowledge_agent.providers import HashEmbeddings


class ToolCallingFakeChatModel(FakeMessagesListChatModel):
    def bind_tools(self, tools: Any, **kwargs: Any) -> Any:
        return self


def test_model_supervisor_delegates_to_ticket_agent() -> None:
    model = FakeListChatModel(responses=["ticket"])
    supervisor = SupervisorAgent(model)

    result = asyncio.run(
        supervisor.run(
            {
                "question": "请创建工单：多人无法连接VPN",
                "messages": [],
                "agent_steps": [],
            }
        )
    )

    assert result["route"] == "ticket"
    assert result["agent_steps"][0]["model_used"] is True


def test_context_manager_uses_model_to_select_related_history() -> None:
    model = FakeListChatModel(
        responses=[
            '{"mode":"follow_up",'
            '"standalone_question":"VPN证书过期仍无法连接，应该联系哪个部门？",'
            '"related_message_indexes":[0],'
            '"reason":"当前问题承接VPN故障"}'
        ]
    )
    manager = ConversationContextManager(model)

    result = asyncio.run(
        manager.run(
            {
                "question": "应该联系哪个部门？",
                "conversation_history": [
                    {"role": "user", "content": "VPN提示证书过期怎么办？"},
                    {"role": "assistant", "content": "请申请更新设备证书。"},
                ],
                "messages": [],
                "agent_steps": [],
            }
        )
    )

    assert result["context_mode"] == "follow_up"
    assert result["resolved_question"] == "VPN证书过期仍无法连接，应该联系哪个部门？"
    assert len(result["selected_history"]) == 2
    assert result["agent_steps"][0]["model_used"] is True


def test_ticket_agent_uses_model_to_create_structured_draft(tmp_path: Path) -> None:
    database = Database(tmp_path / "business.db")
    database.initialize()
    user = database.create_user("employee", "password123")
    thread_id = "multi-agent-test-thread"
    database.ensure_thread(thread_id, user["id"])
    model = FakeListChatModel(responses=['{"title":"研发组VPN服务中断","priority":"HIGH"}'])
    ticket_agent = TicketAgent(database, model)

    result = asyncio.run(
        ticket_agent.prepare_draft(
            {
                "question": "创建工单：研发组多人无法连接VPN",
                "thread_id": thread_id,
                "user_id": user["id"],
                "messages": [],
                "agent_steps": [],
            }
        )
    )

    ticket = database.get_ticket(result["ticket_id"])
    assert ticket is not None
    assert ticket["title"] == "研发组VPN服务中断"
    assert ticket["priority"] == "HIGH"
    assert ticket["status"] == "DRAFT"
    assert result["agent_steps"][0]["model_used"] is True


def test_ticket_agent_dynamically_calls_draft_tool(tmp_path: Path) -> None:
    database = Database(tmp_path / "business.db")
    database.initialize()
    user = database.create_user("tool-user", "password123")
    thread_id = "ticket-tool-thread"
    database.ensure_thread(thread_id, user["id"])
    model = ToolCallingFakeChatModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "create_ticket_draft",
                        "args": {"title": "研发组VPN中断", "priority": "HIGH"},
                        "id": "ticket-tool-call",
                        "type": "tool_call",
                    }
                ],
            )
        ]
    )
    ticket_agent = TicketAgent(database, model)

    result = asyncio.run(
        ticket_agent.prepare_draft(
            {
                "question": "创建工单：研发组VPN中断",
                "thread_id": thread_id,
                "user_id": user["id"],
                "messages": [],
                "agent_steps": [],
            }
        )
    )

    assert result["ticket_ready"] is True
    assert database.get_ticket(result["ticket_id"])["status"] == "DRAFT"
    assert isinstance(result["messages"][-1], ToolMessage)
    assert "调用受限草稿工具" in result["agent_steps"][-1]["detail"]


def test_ticket_agent_skips_tool_when_information_is_missing(tmp_path: Path) -> None:
    database = Database(tmp_path / "business.db")
    database.initialize()
    user = database.create_user("clarify-user", "password123")
    thread_id = "ticket-clarify-thread"
    database.ensure_thread(thread_id, user["id"])
    model = ToolCallingFakeChatModel(
        responses=[AIMessage(content="请补充需要报修的设备或具体故障现象。")]
    )
    ticket_agent = TicketAgent(database, model)

    result = asyncio.run(
        ticket_agent.prepare_draft(
            {
                "question": "帮我创建工单",
                "thread_id": thread_id,
                "user_id": user["id"],
                "messages": [],
                "agent_steps": [],
            }
        )
    )

    assert result["ticket_ready"] is False
    assert database.list_tickets(user["id"]) == []
    assert "补充" in result["answer"]
    assert result["agent_steps"][-1]["action"] == "skip_draft_tool"


def test_knowledge_agent_executes_dynamic_search_tool(tmp_path: Path) -> None:
    database = Database(tmp_path / "business.db")
    database.initialize()
    user = database.create_user("knowledge-tool-user", "password123")
    database.create_document(
        "VPN处理手册",
        "IT-TOOL-001",
        "VPN提示证书过期时，应联系IT服务台更新设备证书，不要反复尝试密码。",
        user["id"],
    )
    settings = Settings(
        _env_file=None,
        database_path=tmp_path / "business.db",
        checkpoint_path=tmp_path / "checkpoints.db",
        chat_provider="demo",
        embedding_provider="hash",
        seed_documents=False,
    )
    knowledge_base = KnowledgeBase(database, HashEmbeddings(), settings)
    knowledge_base.rebuild()
    model = ToolCallingFakeChatModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "search_enterprise_knowledge",
                        "args": {"query": "VPN证书过期"},
                        "id": "knowledge-tool-call",
                        "type": "tool_call",
                    }
                ],
            ),
            AIMessage(content="请联系IT服务台更新设备证书。[资料1]"),
        ]
    )
    knowledge_agent = KnowledgeAgent(knowledge_base, AnswerGenerator(model)).build()

    result = asyncio.run(
        knowledge_agent.ainvoke(
            {
                "question": "VPN证书过期怎么办？",
                "resolved_question": "VPN证书过期怎么办？",
                "search_query": "VPN证书过期",
                "thread_id": "knowledge-tool-thread",
                "messages": [],
                "agent_steps": [],
            }
        )
    )

    assert result["sources"][0]["source"] == "IT-TOOL-001"
    assert "资料1" in result["answer"]
    assert result["agent_steps"][-2]["action"] == "decide_tool"
    assert result["agent_steps"][-1]["action"] == "use_tool_result"


def test_knowledge_agent_can_answer_without_tool(tmp_path: Path) -> None:
    database = Database(tmp_path / "business.db")
    database.initialize()
    settings = Settings(
        _env_file=None,
        database_path=tmp_path / "business.db",
        checkpoint_path=tmp_path / "checkpoints.db",
        chat_provider="demo",
        embedding_provider="hash",
        seed_documents=False,
    )
    knowledge_base = KnowledgeBase(database, HashEmbeddings(), settings)
    knowledge_base.rebuild()
    model = ToolCallingFakeChatModel(
        responses=[AIMessage(content="这个请求无需查询企业知识库。")]
    )
    knowledge_agent = KnowledgeAgent(knowledge_base, AnswerGenerator(model)).build()

    result = asyncio.run(
        knowledge_agent.ainvoke(
            {
                "question": "说明你的服务范围",
                "resolved_question": "说明你的服务范围",
                "thread_id": "knowledge-no-tool-thread",
                "messages": [],
                "agent_steps": [],
            }
        )
    )

    assert result["answer"] == "这个请求无需查询企业知识库。"
    assert result["sources"] == []
    assert result["agent_steps"][-1]["action"] == "decide_tool"


def test_query_planner_agent_uses_model_to_rewrite_search_query() -> None:
    model = FakeListChatModel(responses=["VPN 证书过期 更新流程"])
    planner = QueryPlannerAgent(model)

    result = asyncio.run(
        planner.run(
            {
                "question": "请问VPN提示证书过期应该怎么办？",
                "messages": [],
                "agent_steps": [],
            }
        )
    )

    assert result["search_query"] == "VPN 证书过期 更新流程"
    assert result["agent_steps"][0]["agent"] == "query_planner_agent"
    assert result["agent_steps"][0]["model_used"] is True


def test_ticket_triage_agent_classifies_and_assigns_with_model(tmp_path: Path) -> None:
    database = Database(tmp_path / "business.db")
    database.initialize()
    user = database.create_user("triage-user", "password123")
    thread_id = "triage-test-thread"
    database.ensure_thread(thread_id, user["id"])
    ticket = database.create_ticket(
        thread_id,
        user["id"],
        "研发组VPN中断",
        "研发组多人VPN无法连接",
        "MEDIUM",
    )
    model = FakeListChatModel(
        responses=[
            '{"category":"NETWORK","impact":"TEAM","priority":"HIGH",'
            '"assigned_team":"NETWORK_TEAM"}'
        ]
    )
    triage_agent = TicketTriageAgent(database, model)

    result = asyncio.run(
        triage_agent.run(
            {
                "question": "研发组多人VPN无法连接",
                "ticket_id": ticket["id"],
                "ticket_title": ticket["title"],
                "ticket_priority": ticket["priority"],
                "user_id": user["id"],
                "messages": [],
                "agent_steps": [],
            }
        )
    )

    updated = database.get_ticket(ticket["id"])
    assert updated is not None
    assert updated["category"] == "NETWORK"
    assert updated["impact"] == "TEAM"
    assert updated["priority"] == "HIGH"
    assert updated["assigned_team"] == "NETWORK_TEAM"
    assert result["agent_steps"][0]["agent"] == "ticket_triage_agent"
    assert result["agent_steps"][0]["model_used"] is True
