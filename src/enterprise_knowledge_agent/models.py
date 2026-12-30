from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field

Role = Literal["admin", "employee"]
TicketStatus = Literal["DRAFT", "OPEN", "PROCESSING", "RESOLVED", "CLOSED", "CANCELLED"]


class RegisterRequest(BaseModel):
    username: str = Field(min_length=3, max_length=40, pattern=r"^[A-Za-z0-9_\-]+$")
    password: str = Field(min_length=8, max_length=128)


class LoginRequest(BaseModel):
    username: str
    password: str


class UserView(BaseModel):
    id: str
    username: str
    role: Role
    created_at: datetime


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    expires_at: datetime
    user: UserView


class DocumentCreate(BaseModel):
    title: str = Field(min_length=2, max_length=120)
    source: str = Field(default="internal", min_length=1, max_length=200)
    content: str = Field(min_length=20, max_length=100_000)


class DocumentView(BaseModel):
    id: str
    title: str
    source: str
    content_preview: str
    created_by: str
    created_at: datetime
    updated_at: datetime


class SourceView(BaseModel):
    document_id: str
    title: str
    source: str
    chunk_index: int
    excerpt: str
    score: float


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000)
    thread_id: str | None = Field(default=None, max_length=100)


class ApprovalView(BaseModel):
    ticket_id: str
    title: str
    description: str
    priority: Literal["LOW", "MEDIUM", "HIGH"]
    category: Literal["NETWORK", "ACCOUNT", "HARDWARE", "SOFTWARE", "SECURITY", "OTHER"]
    impact: Literal["INDIVIDUAL", "TEAM", "COMPANY"]
    assigned_team: Literal[
        "NETWORK_TEAM", "SERVICE_DESK", "ENDPOINT_TEAM", "APP_TEAM", "SECURITY_TEAM"
    ]
    prompt: str


class AgentStepView(BaseModel):
    agent: str
    action: str
    elapsed_ms: float
    model_used: bool
    detail: str


class ChatResponse(BaseModel):
    thread_id: str
    route: Literal["greeting", "knowledge", "ticket", "history", "out_of_scope"]
    answer: str
    trace_id: str
    active_agent: str
    agent_steps: list[AgentStepView] = Field(default_factory=list)
    sources: list[SourceView] = Field(default_factory=list)
    requires_approval: bool = False
    approval: ApprovalView | None = None


class TicketDecisionRequest(BaseModel):
    approved: bool
    reason: str | None = Field(default=None, max_length=500)


class TicketStatusRequest(BaseModel):
    status: Literal["PROCESSING", "RESOLVED", "CLOSED"]
    reason: str | None = Field(default=None, max_length=500)


class TicketView(BaseModel):
    id: str
    thread_id: str
    user_id: str
    title: str
    description: str
    priority: Literal["LOW", "MEDIUM", "HIGH"]
    category: Literal["NETWORK", "ACCOUNT", "HARDWARE", "SOFTWARE", "SECURITY", "OTHER"]
    impact: Literal["INDIVIDUAL", "TEAM", "COMPANY"]
    assigned_team: Literal[
        "NETWORK_TEAM", "SERVICE_DESK", "ENDPOINT_TEAM", "APP_TEAM", "SECURITY_TEAM"
    ]
    status: TicketStatus
    decision_reason: str | None = None
    created_at: datetime
    updated_at: datetime


class MessageView(BaseModel):
    id: int
    thread_id: str
    role: Literal["user", "assistant"]
    content: str
    created_at: datetime


class AuditView(BaseModel):
    id: int
    user_id: str | None
    username: str | None = None
    action: str
    resource_type: str
    resource_id: str | None
    detail: str
    created_at: datetime
