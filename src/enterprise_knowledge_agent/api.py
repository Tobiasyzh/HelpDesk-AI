import asyncio
import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any

from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.responses import HTMLResponse, StreamingResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from openai import APIConnectionError, APIStatusError, AuthenticationError, RateLimitError

from enterprise_knowledge_agent.agent import EnterpriseMultiAgent
from enterprise_knowledge_agent.answering import AnswerGenerator
from enterprise_knowledge_agent.config import Settings, get_settings
from enterprise_knowledge_agent.database import Database
from enterprise_knowledge_agent.knowledge import KnowledgeBase
from enterprise_knowledge_agent.models import (
    AuditView,
    ChatRequest,
    ChatResponse,
    DocumentCreate,
    DocumentView,
    LoginRequest,
    MessageView,
    RegisterRequest,
    TicketDecisionRequest,
    TicketStatusRequest,
    TicketView,
    TokenResponse,
    UserView,
)
from enterprise_knowledge_agent.providers import build_chat_model, build_embeddings
from enterprise_knowledge_agent.security import (
    InvalidTokenError,
    create_access_token,
    decode_access_token,
    verify_password,
)
from enterprise_knowledge_agent.service import ApplicationService

bearer = HTTPBearer(auto_error=False)


def public_model_error(exc: Exception) -> str:
    if isinstance(exc, AuthenticationError):
        return "模型服务认证失败，请检查.env中的API Key并重启服务"
    if isinstance(exc, RateLimitError):
        return "模型服务触发限流或余额不足，请稍后重试"
    if isinstance(exc, APIConnectionError):
        return "无法连接模型服务，请检查网络和Base URL"
    if isinstance(exc, APIStatusError):
        return f"模型服务返回异常状态：HTTP {exc.status_code}"
    return "模型服务调用失败"


def document_view(record: dict[str, Any]) -> DocumentView:
    return DocumentView(
        id=record["id"],
        title=record["title"],
        source=record["source"],
        content_preview=record["content"][:180],
        created_by=record["creator_name"],
        created_at=record["created_at"],
        updated_at=record["updated_at"],
    )


def get_database(request: Request) -> Database:
    return request.app.state.database


def get_service(request: Request) -> ApplicationService:
    return request.app.state.service


def get_current_user(
    request: Request,
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer)],
) -> dict[str, Any]:
    if not credentials:
        raise HTTPException(status_code=401, detail="请先登录")
    settings: Settings = request.app.state.settings
    try:
        payload = decode_access_token(credentials.credentials, settings.secret_key)
    except InvalidTokenError as exc:
        raise HTTPException(status_code=401, detail=str(exc)) from exc
    user = request.app.state.database.get_user(payload["sub"])
    if not user:
        raise HTTPException(status_code=401, detail="用户不存在")
    return user


def require_admin(user: Annotated[dict[str, Any], Depends(get_current_user)]) -> dict[str, Any]:
    if user["role"] != "admin":
        raise HTTPException(status_code=403, detail="需要管理员权限")
    return user


def create_app(settings: Settings | None = None) -> FastAPI:
    resolved_settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        resolved_settings.ensure_directories()
        database = Database(resolved_settings.database_path)
        database.initialize()
        admin = database.ensure_admin(
            resolved_settings.admin_username, resolved_settings.admin_password
        )
        seed_path = Path(__file__).parent / "seed_documents.json"
        if resolved_settings.seed_documents:
            database.seed_documents(seed_path, admin["id"])
        embeddings = build_embeddings(resolved_settings)
        knowledge_base = KnowledgeBase(database, embeddings, resolved_settings)
        knowledge_base.rebuild()
        model = build_chat_model(resolved_settings)
        async with AsyncSqliteSaver.from_conn_string(
            str(resolved_settings.checkpoint_path)
        ) as checkpointer:
            graph = EnterpriseMultiAgent(
                database,
                knowledge_base,
                AnswerGenerator(model),
                model,
            ).build(checkpointer)
            app.state.settings = resolved_settings
            app.state.database = database
            app.state.knowledge_base = knowledge_base
            app.state.service = ApplicationService(
                resolved_settings, database, knowledge_base, graph
            )
            yield

    app = FastAPI(title=resolved_settings.app_name, version="0.1.0", lifespan=lifespan)

    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    async def index() -> HTMLResponse:
        html_path = Path(__file__).parent / "web" / "index.html"
        return HTMLResponse(html_path.read_text(encoding="utf-8"))

    @app.get("/health")
    async def health(request: Request) -> dict[str, Any]:
        stats = request.app.state.knowledge_base.stats
        return {
            "status": "ok",
            "chat_provider": resolved_settings.chat_provider,
            "embedding_provider": resolved_settings.embedding_provider,
            "langsmith_tracing": resolved_settings.langsmith_tracing,
            "langsmith_configured": bool(resolved_settings.langsmith_api_key),
            "architecture": "supervisor_multi_agent",
            "agents": [
                "supervisor",
                "query_planner_agent",
                "knowledge_agent",
                "ticket_agent",
                "ticket_triage_agent",
            ],
            "documents": stats.document_count,
            "chunks": stats.chunk_count,
        }

    @app.post("/api/v1/auth/register", response_model=UserView, status_code=201)
    async def register(
        payload: RegisterRequest,
        database: Annotated[Database, Depends(get_database)],
    ) -> Any:
        try:
            user = database.create_user(payload.username, payload.password)
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        database.audit(user["id"], "auth.register", "user", user["id"])
        return user

    @app.post("/api/v1/auth/login", response_model=TokenResponse)
    async def login(payload: LoginRequest, request: Request) -> TokenResponse:
        database: Database = request.app.state.database
        user = database.get_user_by_username(payload.username)
        if not user or not verify_password(payload.password, user["password_hash"]):
            raise HTTPException(status_code=401, detail="用户名或密码错误")
        token, expires_at = create_access_token(
            user, resolved_settings.secret_key, resolved_settings.access_token_expire_minutes
        )
        database.audit(user["id"], "auth.login", "user", user["id"])
        return TokenResponse(access_token=token, expires_at=expires_at, user=UserView(**user))

    @app.get("/api/v1/users/me", response_model=UserView)
    async def me(user: Annotated[dict[str, Any], Depends(get_current_user)]) -> Any:
        return user

    @app.get("/api/v1/documents", response_model=list[DocumentView])
    async def list_documents(
        user: Annotated[dict[str, Any], Depends(get_current_user)],
        database: Annotated[Database, Depends(get_database)],
    ) -> list[DocumentView]:
        return [document_view(record) for record in database.list_documents()]

    @app.post("/api/v1/documents", response_model=DocumentView, status_code=201)
    async def create_document(
        payload: DocumentCreate,
        user: Annotated[dict[str, Any], Depends(require_admin)],
        request: Request,
    ) -> DocumentView:
        record = request.app.state.database.create_document(
            payload.title, payload.source, payload.content, user["id"]
        )
        request.app.state.knowledge_base.rebuild()
        return document_view(record)

    @app.delete("/api/v1/documents/{document_id}", status_code=204)
    async def delete_document(
        document_id: str,
        user: Annotated[dict[str, Any], Depends(require_admin)],
        request: Request,
    ) -> None:
        if not request.app.state.database.delete_document(document_id, user["id"]):
            raise HTTPException(status_code=404, detail="文档不存在")
        request.app.state.knowledge_base.rebuild()

    @app.post("/api/v1/chat", response_model=ChatResponse)
    async def chat(
        payload: ChatRequest,
        user: Annotated[dict[str, Any], Depends(get_current_user)],
        service: Annotated[ApplicationService, Depends(get_service)],
    ) -> ChatResponse:
        try:
            return await service.chat(user, payload.question, payload.thread_id)
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except (
            AuthenticationError,
            RateLimitError,
            APIConnectionError,
            APIStatusError,
        ) as exc:
            raise HTTPException(status_code=502, detail=public_model_error(exc)) from exc

    @app.post("/api/v1/chat/stream")
    async def stream_chat(
        payload: ChatRequest,
        user: Annotated[dict[str, Any], Depends(get_current_user)],
        service: Annotated[ApplicationService, Depends(get_service)],
    ) -> StreamingResponse:
        async def events() -> AsyncIterator[str]:
            try:
                response = await service.chat(user, payload.question, payload.thread_id)
                metadata = response.model_dump(exclude={"answer"}, mode="json")
                yield f"event: metadata\ndata: {json.dumps(metadata, ensure_ascii=False)}\n\n"
                for start in range(0, len(response.answer), 24):
                    chunk = response.answer[start : start + 24]
                    data = json.dumps({"content": chunk}, ensure_ascii=False)
                    yield f"event: token\ndata: {data}\n\n"
                    await asyncio.sleep(0)
                yield "event: done\ndata: {}\n\n"
            except (
                AuthenticationError,
                RateLimitError,
                APIConnectionError,
                APIStatusError,
            ) as exc:
                data = json.dumps({"detail": public_model_error(exc)}, ensure_ascii=False)
                yield f"event: error\ndata: {data}\n\n"
            except Exception:
                data = json.dumps({"detail": "服务器处理请求失败"}, ensure_ascii=False)
                yield f"event: error\ndata: {data}\n\n"

        return StreamingResponse(events(), media_type="text/event-stream")

    @app.get("/api/v1/threads/{thread_id}/messages", response_model=list[MessageView])
    async def history(
        thread_id: str,
        user: Annotated[dict[str, Any], Depends(get_current_user)],
        database: Annotated[Database, Depends(get_database)],
    ) -> Any:
        try:
            return database.list_messages(thread_id, user["id"])
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc

    @app.get("/api/v1/tickets", response_model=list[TicketView])
    async def list_tickets(
        user: Annotated[dict[str, Any], Depends(get_current_user)],
        database: Annotated[Database, Depends(get_database)],
    ) -> Any:
        return database.list_tickets(None if user["role"] == "admin" else user["id"])

    @app.post("/api/v1/tickets/{ticket_id}/decision", response_model=ChatResponse)
    async def decide_ticket(
        ticket_id: str,
        payload: TicketDecisionRequest,
        user: Annotated[dict[str, Any], Depends(get_current_user)],
        service: Annotated[ApplicationService, Depends(get_service)],
    ) -> ChatResponse:
        try:
            return await service.decide_ticket(user, ticket_id, payload.approved, payload.reason)
        except LookupError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @app.patch("/api/v1/tickets/{ticket_id}/status", response_model=TicketView)
    async def update_ticket_status(
        ticket_id: str,
        payload: TicketStatusRequest,
        user: Annotated[dict[str, Any], Depends(require_admin)],
        service: Annotated[ApplicationService, Depends(get_service)],
    ) -> Any:
        try:
            return service.transition_ticket(user, ticket_id, payload.status, payload.reason)
        except LookupError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @app.get("/api/v1/audit", response_model=list[AuditView])
    async def audit_logs(
        user: Annotated[dict[str, Any], Depends(require_admin)],
        database: Annotated[Database, Depends(get_database)],
        limit: Annotated[int, Query(ge=1, le=500)] = 100,
    ) -> Any:
        return database.list_audit_logs(limit)

    return app


app = create_app()
