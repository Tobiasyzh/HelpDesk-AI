import json
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from threading import RLock
from typing import Any
from uuid import uuid4

from enterprise_knowledge_agent.security import hash_password


def utc_now() -> str:
    return datetime.now(UTC).isoformat()


class Database:
    """Small repository layer for business data; LangGraph checkpoints stay separate."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = RLock()

    @contextmanager
    def connection(self) -> Iterator[sqlite3.Connection]:
        connection = sqlite3.connect(self.path, timeout=30, check_same_thread=False)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        try:
            yield connection
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    def initialize(self) -> None:
        schema = """
        CREATE TABLE IF NOT EXISTS users (
            id TEXT PRIMARY KEY,
            username TEXT NOT NULL UNIQUE COLLATE NOCASE,
            password_hash TEXT NOT NULL,
            role TEXT NOT NULL CHECK(role IN ('admin', 'employee')),
            created_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS documents (
            id TEXT PRIMARY KEY,
            title TEXT NOT NULL,
            source TEXT NOT NULL,
            content TEXT NOT NULL,
            created_by TEXT NOT NULL REFERENCES users(id),
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS threads (
            id TEXT PRIMARY KEY,
            user_id TEXT NOT NULL REFERENCES users(id),
            created_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS chat_messages (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            thread_id TEXT NOT NULL REFERENCES threads(id),
            user_id TEXT NOT NULL REFERENCES users(id),
            role TEXT NOT NULL CHECK(role IN ('user', 'assistant')),
            content TEXT NOT NULL,
            created_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS tickets (
            id TEXT PRIMARY KEY,
            thread_id TEXT NOT NULL REFERENCES threads(id),
            user_id TEXT NOT NULL REFERENCES users(id),
            title TEXT NOT NULL,
            description TEXT NOT NULL,
            priority TEXT NOT NULL CHECK(priority IN ('LOW', 'MEDIUM', 'HIGH')),
            status TEXT NOT NULL CHECK(status IN (
                'DRAFT','OPEN','PROCESSING','RESOLVED','CLOSED','CANCELLED'
            )),
            decision_reason TEXT,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS audit_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id TEXT REFERENCES users(id),
            action TEXT NOT NULL,
            resource_type TEXT NOT NULL,
            resource_id TEXT,
            detail TEXT NOT NULL,
            created_at TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_messages_thread ON chat_messages(thread_id, id);
        CREATE INDEX IF NOT EXISTS idx_tickets_user ON tickets(user_id, created_at DESC);
        CREATE INDEX IF NOT EXISTS idx_audit_created ON audit_logs(created_at DESC);
        """
        with self._lock, self.connection() as connection:
            connection.executescript(schema)
            ticket_columns = {
                row["name"] for row in connection.execute("PRAGMA table_info(tickets)").fetchall()
            }
            migrations = {
                "category": "TEXT NOT NULL DEFAULT 'OTHER'",
                "impact": "TEXT NOT NULL DEFAULT 'INDIVIDUAL'",
                "assigned_team": "TEXT NOT NULL DEFAULT 'SERVICE_DESK'",
            }
            for column, definition in migrations.items():
                if column not in ticket_columns:
                    connection.execute(f"ALTER TABLE tickets ADD COLUMN {column} {definition}")

    def ensure_admin(self, username: str, password: str) -> dict[str, Any]:
        existing = self.get_user_by_username(username)
        if existing:
            return existing
        return self.create_user(username, password, role="admin")

    def create_user(self, username: str, password: str, role: str = "employee") -> dict[str, Any]:
        user_id = str(uuid4())
        created_at = utc_now()
        encoded_password = hash_password(password)
        try:
            with self._lock, self.connection() as connection:
                connection.execute(
                    """INSERT INTO users(id,username,password_hash,role,created_at)
                    VALUES(?,?,?,?,?)""",
                    (user_id, username, encoded_password, role, created_at),
                )
        except sqlite3.IntegrityError as exc:
            raise ValueError("用户名已存在") from exc
        return self.get_user(user_id)  # type: ignore[return-value]

    def get_user(self, user_id: str) -> dict[str, Any] | None:
        with self.connection() as connection:
            row = connection.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()
        return dict(row) if row else None

    def get_user_by_username(self, username: str) -> dict[str, Any] | None:
        with self.connection() as connection:
            row = connection.execute(
                "SELECT * FROM users WHERE username = ? COLLATE NOCASE", (username,)
            ).fetchone()
        return dict(row) if row else None

    def create_document(
        self, title: str, source: str, content: str, created_by: str
    ) -> dict[str, Any]:
        document_id = str(uuid4())
        now = utc_now()
        with self._lock, self.connection() as connection:
            connection.execute(
                """INSERT INTO documents(id,title,source,content,created_by,created_at,updated_at)
                VALUES(?,?,?,?,?,?,?)""",
                (document_id, title, source, content, created_by, now, now),
            )
        self.audit(created_by, "document.create", "document", document_id, {"title": title})
        return self.get_document(document_id)  # type: ignore[return-value]

    def get_document(self, document_id: str) -> dict[str, Any] | None:
        with self.connection() as connection:
            row = connection.execute(
                """SELECT d.*, u.username AS creator_name FROM documents d
                JOIN users u ON u.id = d.created_by WHERE d.id = ?""",
                (document_id,),
            ).fetchone()
        return dict(row) if row else None

    def list_documents(self) -> list[dict[str, Any]]:
        with self.connection() as connection:
            rows = connection.execute(
                """SELECT d.*, u.username AS creator_name FROM documents d
                JOIN users u ON u.id = d.created_by ORDER BY d.updated_at DESC"""
            ).fetchall()
        return [dict(row) for row in rows]

    def delete_document(self, document_id: str, actor_id: str) -> bool:
        document = self.get_document(document_id)
        if not document:
            return False
        with self._lock, self.connection() as connection:
            connection.execute("DELETE FROM documents WHERE id = ?", (document_id,))
        self.audit(
            actor_id, "document.delete", "document", document_id, {"title": document["title"]}
        )
        return True

    def seed_documents(self, seed_path: Path, admin_id: str) -> int:
        if self.list_documents() or not seed_path.exists():
            return 0
        records = json.loads(seed_path.read_text(encoding="utf-8"))
        for record in records:
            self.create_document(
                title=record["title"],
                source=record["source"],
                content=record["content"],
                created_by=admin_id,
            )
        return len(records)

    def ensure_thread(self, thread_id: str, user_id: str) -> None:
        with self._lock, self.connection() as connection:
            row = connection.execute(
                "SELECT user_id FROM threads WHERE id = ?", (thread_id,)
            ).fetchone()
            if row and row["user_id"] != user_id:
                raise PermissionError("该会话不属于当前用户")
            if not row:
                connection.execute(
                    "INSERT INTO threads(id,user_id,created_at) VALUES(?,?,?)",
                    (thread_id, user_id, utc_now()),
                )

    def add_message(self, thread_id: str, user_id: str, role: str, content: str) -> None:
        with self._lock, self.connection() as connection:
            connection.execute(
                """INSERT INTO chat_messages(thread_id,user_id,role,content,created_at)
                VALUES(?,?,?,?,?)""",
                (thread_id, user_id, role, content, utc_now()),
            )

    def list_messages(self, thread_id: str, user_id: str) -> list[dict[str, Any]]:
        self.ensure_thread(thread_id, user_id)
        with self.connection() as connection:
            rows = connection.execute(
                """SELECT id,thread_id,role,content,created_at FROM chat_messages
                WHERE thread_id = ? ORDER BY id""",
                (thread_id,),
            ).fetchall()
        return [dict(row) for row in rows]

    def list_recent_messages(
        self, thread_id: str, user_id: str, limit: int = 8
    ) -> list[dict[str, Any]]:
        self.ensure_thread(thread_id, user_id)
        with self.connection() as connection:
            rows = connection.execute(
                """SELECT id,thread_id,role,content,created_at FROM chat_messages
                WHERE thread_id = ? ORDER BY id DESC LIMIT ?""",
                (thread_id, limit),
            ).fetchall()
        return [dict(row) for row in reversed(rows)]

    def create_ticket(
        self,
        thread_id: str,
        user_id: str,
        title: str,
        description: str,
        priority: str,
        *,
        ticket_id: str | None = None,
    ) -> dict[str, Any]:
        ticket_id = ticket_id or str(uuid4())
        now = utc_now()
        with self._lock, self.connection() as connection:
            inserted = connection.execute(
                """INSERT INTO tickets(
                    id,thread_id,user_id,title,description,priority,status,created_at,updated_at
                ) VALUES(?,?,?,?,?,?, 'DRAFT',?,?) ON CONFLICT(id) DO NOTHING""",
                (ticket_id, thread_id, user_id, title, description, priority, now, now),
            )
            if not inserted.rowcount:
                row = connection.execute(
                    "SELECT * FROM tickets WHERE id=? AND user_id=? AND thread_id=?",
                    (ticket_id, user_id, thread_id),
                ).fetchone()
                if not row or row["description"] != description or row["status"] != "DRAFT":
                    raise ValueError("工单请求冲突")
                return dict(row)
        self.audit(user_id, "ticket.draft", "ticket", ticket_id, {"priority": priority})
        return self.get_ticket(ticket_id)  # type: ignore[return-value]

    def get_ticket(self, ticket_id: str) -> dict[str, Any] | None:
        with self.connection() as connection:
            row = connection.execute("SELECT * FROM tickets WHERE id = ?", (ticket_id,)).fetchone()
        return dict(row) if row else None

    def triage_ticket(
        self,
        ticket_id: str,
        *,
        category: str,
        impact: str,
        priority: str,
        assigned_team: str,
        actor_id: str,
    ) -> dict[str, Any]:
        if not self.get_ticket(ticket_id):
            raise LookupError("工单不存在")
        with self._lock, self.connection() as connection:
            connection.execute(
                """UPDATE tickets
                SET category = ?, impact = ?, priority = ?, assigned_team = ?, updated_at = ?
                WHERE id = ?""",
                (category, impact, priority, assigned_team, utc_now(), ticket_id),
            )
        self.audit(
            actor_id,
            "ticket.triage",
            "ticket",
            ticket_id,
            {
                "category": category,
                "impact": impact,
                "priority": priority,
                "assigned_team": assigned_team,
            },
        )
        return self.get_ticket(ticket_id)  # type: ignore[return-value]

    def list_tickets(self, user_id: str | None = None) -> list[dict[str, Any]]:
        query = "SELECT * FROM tickets"
        params: tuple[Any, ...] = ()
        if user_id:
            query += " WHERE user_id = ?"
            params = (user_id,)
        query += " ORDER BY created_at DESC"
        with self.connection() as connection:
            rows = connection.execute(query, params).fetchall()
        return [dict(row) for row in rows]

    def update_ticket_status(
        self,
        ticket_id: str,
        status: str,
        actor_id: str,
        reason: str | None = None,
        *,
        expected: str,
    ) -> dict[str, Any]:
        with self._lock, self.connection() as connection:
            updated = connection.execute(
                """UPDATE tickets SET status = ?, decision_reason = COALESCE(?,decision_reason),
                updated_at = ? WHERE id = ? AND status = ?""",
                (status, reason, utc_now(), ticket_id, expected),
            )
            if not updated.rowcount:
                raise ValueError("工单状态已变更，请刷新后重试")
        self.audit(actor_id, f"ticket.{status.lower()}", "ticket", ticket_id, {"reason": reason})
        return self.get_ticket(ticket_id)  # type: ignore[return-value]

    def audit(
        self,
        user_id: str | None,
        action: str,
        resource_type: str,
        resource_id: str | None,
        detail: dict[str, Any] | None = None,
    ) -> None:
        with self._lock, self.connection() as connection:
            connection.execute(
                """INSERT INTO audit_logs(
                    user_id,action,resource_type,resource_id,detail,created_at
                ) VALUES(?,?,?,?,?,?)""",
                (
                    user_id,
                    action,
                    resource_type,
                    resource_id,
                    json.dumps(detail or {}, ensure_ascii=False),
                    utc_now(),
                ),
            )

    def list_audit_logs(self, limit: int = 100) -> list[dict[str, Any]]:
        with self.connection() as connection:
            rows = connection.execute(
                """SELECT a.*,u.username FROM audit_logs a LEFT JOIN users u ON u.id=a.user_id
                ORDER BY a.id DESC LIMIT ?""",
                (limit,),
            ).fetchall()
        return [dict(row) for row in rows]
