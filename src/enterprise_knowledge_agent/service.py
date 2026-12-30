from typing import Any
from uuid import UUID, uuid4

from langchain_core.messages import HumanMessage
from langchain_core.runnables import RunnableConfig
from langgraph.types import Command
from langsmith import tracing_context

from enterprise_knowledge_agent.config import Settings
from enterprise_knowledge_agent.database import Database
from enterprise_knowledge_agent.knowledge import KnowledgeBase
from enterprise_knowledge_agent.models import (
    AgentStepView,
    ApprovalView,
    ChatResponse,
    SourceView,
)


class ApplicationService:
    def __init__(
        self,
        settings: Settings,
        database: Database,
        knowledge_base: KnowledgeBase,
        graph: Any,
    ) -> None:
        self.settings = settings
        self.database = database
        self.knowledge_base = knowledge_base
        self.graph = graph

    def graph_config(
        self,
        thread_id: str,
        user: dict[str, Any],
        run_id: UUID,
        run_name: str,
    ) -> RunnableConfig:
        return RunnableConfig(
            configurable={"thread_id": thread_id, "user_id": user["id"]},
            run_id=run_id,
            run_name=run_name,
            tags=["enterprise-agent", "multi-agent", f"role:{user['role']}"],
            metadata={
                "thread_id": thread_id,
                "user_id": user["id"],
                "environment": self.settings.environment,
                "chat_provider": self.settings.chat_provider,
            },
        )

    async def chat(
        self, user: dict[str, Any], question: str, thread_id: str | None
    ) -> ChatResponse:
        resolved_thread_id = thread_id or str(uuid4())
        run_id = uuid4()
        self.database.ensure_thread(resolved_thread_id, user["id"])
        recent_messages = self.database.list_recent_messages(
            resolved_thread_id, user["id"], limit=8
        )
        self.database.add_message(resolved_thread_id, user["id"], "user", question)
        config = self.graph_config(
            resolved_thread_id, user, run_id, "enterprise_multi_agent_request"
        )
        with tracing_context(
            enabled=self.settings.langsmith_tracing,
            project_name=self.settings.langsmith_project,
            tags=["enterprise-agent", "multi-agent"],
        ):
            result = await self.graph.ainvoke(
                {
                    "messages": [HumanMessage(content=question)],
                    "draft_id": str(run_id),
                    "question": question,
                    "resolved_question": question,
                    "conversation_history": [
                        {"role": message["role"], "content": message["content"]}
                        for message in recent_messages
                    ],
                    "thread_id": resolved_thread_id,
                    "user_id": user["id"],
                    "agent_steps": [],
                },
                config=config,
            )
        interrupts = result.get("__interrupt__", [])
        if interrupts:
            payload = interrupts[0].value
            answer = "工单草稿已经生成，等待您的确认。"
            self.database.add_message(resolved_thread_id, user["id"], "assistant", answer)
            return ChatResponse(
                thread_id=resolved_thread_id,
                route="ticket",
                answer=answer,
                trace_id=str(run_id),
                active_agent=result.get("active_agent", "ticket_agent"),
                agent_steps=[
                    AgentStepView(**agent_step) for agent_step in result.get("agent_steps", [])
                ],
                requires_approval=True,
                approval=ApprovalView(**payload),
            )

        answer = result["answer"]
        self.database.add_message(resolved_thread_id, user["id"], "assistant", answer)
        return ChatResponse(
            thread_id=resolved_thread_id,
            route=result["route"],
            answer=answer,
            trace_id=str(run_id),
            active_agent=result.get("active_agent", "supervisor"),
            agent_steps=[
                AgentStepView(**agent_step) for agent_step in result.get("agent_steps", [])
            ],
            sources=[SourceView(**source) for source in result.get("sources", [])],
        )

    async def decide_ticket(
        self, user: dict[str, Any], ticket_id: str, approved: bool, reason: str | None
    ) -> ChatResponse:
        ticket = self.database.get_ticket(ticket_id)
        if not ticket:
            raise LookupError("工单不存在")
        if ticket["user_id"] != user["id"] and user["role"] != "admin":
            raise PermissionError("不能操作其他用户的工单")
        if ticket["status"] != "DRAFT":
            raise ValueError("只有DRAFT状态的工单可以确认或取消")
        run_id = uuid4()
        owner = self.database.get_user(ticket["user_id"]) or user
        config = self.graph_config(
            ticket["thread_id"], owner, run_id, "enterprise_ticket_approval_resume"
        )
        with tracing_context(
            enabled=self.settings.langsmith_tracing,
            project_name=self.settings.langsmith_project,
            tags=["enterprise-agent", "multi-agent", "human-in-the-loop"],
        ):
            result = await self.graph.ainvoke(
                Command(
                    resume={
                        "ticket_id": ticket_id,
                        "approved": approved,
                        "reason": reason,
                        "actor_id": user["id"],
                    }
                ),
                config=config,
            )
        answer = result["answer"]
        self.database.add_message(ticket["thread_id"], ticket["user_id"], "assistant", answer)
        return ChatResponse(
            thread_id=ticket["thread_id"],
            route="ticket",
            answer=answer,
            trace_id=str(run_id),
            active_agent="workflow",
            agent_steps=[
                AgentStepView(**agent_step) for agent_step in result.get("agent_steps", [])
            ],
            sources=[],
        )

    def transition_ticket(
        self, user: dict[str, Any], ticket_id: str, status: str, reason: str | None
    ) -> dict[str, Any]:
        if user["role"] != "admin":
            raise PermissionError("只有管理员可以推进工单状态")
        ticket = self.database.get_ticket(ticket_id)
        if not ticket:
            raise LookupError("工单不存在")
        allowed = {
            "OPEN": {"PROCESSING", "CLOSED"},
            "PROCESSING": {"RESOLVED", "CLOSED"},
            "RESOLVED": {"CLOSED"},
        }
        if status not in allowed.get(ticket["status"], set()):
            raise ValueError(f"不允许从 {ticket['status']} 变更为 {status}")
        return self.database.update_ticket_status(
            ticket_id, status, user["id"], reason, expected=ticket["status"]
        )
