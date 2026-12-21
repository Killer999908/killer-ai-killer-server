"""Autonomous task & goal planner tool backed by SQLite."""

from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from killer.core.paths import get_config_dir
from killer.core.registry import ToolRegistry
from killer.core.types import ToolResult
from killer.tools._stubs import BaseTool, ToolSpec


def _ok(data: Any) -> ToolResult:
    content = data if isinstance(data, str) else json.dumps(data, indent=2, default=str)
    return ToolResult(tool_name="plan_manage", content=content, success=True)


def _err(message: str) -> ToolResult:
    return ToolResult(tool_name="plan_manage", content=message, success=False)


def _db_path() -> Path:
    cfg = get_config_dir()
    cfg.mkdir(parents=True, exist_ok=True)
    return cfg / "plans.db"


class _ClosingConnection(sqlite3.Connection):
    """Commit/rollback on exit and always close the handle."""

    def __exit__(self, exc_type, exc, tb):  # type: ignore[override]
        try:
            return super().__exit__(exc_type, exc, tb)
        finally:
            self.close()


def _connect() -> sqlite3.Connection:
    conn = sqlite3.connect(str(_db_path()), factory=_ClosingConnection)
    conn.row_factory = sqlite3.Row
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS tasks (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            parent_id INTEGER,
            title TEXT NOT NULL,
            description TEXT NOT NULL DEFAULT '',
            status TEXT NOT NULL DEFAULT 'pending',
            priority TEXT NOT NULL DEFAULT 'medium',
            created_at REAL NOT NULL,
            updated_at REAL NOT NULL
        )
        """
    )
    conn.commit()
    return conn


@ToolRegistry.register("plan_manage")
class PlanManageTool(BaseTool):
    """Create, list, update, and track multi-step tasks and subtasks across sessions."""

    tool_id = "plan_manage"

    @property
    def spec(self) -> ToolSpec:
        return ToolSpec(
            name="plan_manage",
            description=(
                "Persistent multi-step task & goal planner. Supports creating tasks/subtasks, "
                "updating status/priority, listing plans, and deleting completed/obsolete items."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["create", "list", "update", "delete"],
                        "description": "Planner action.",
                    },
                    "task_id": {
                        "type": "integer",
                        "description": "Task ID (for 'update' or 'delete').",
                    },
                    "parent_id": {
                        "type": "integer",
                        "description": "Optional parent task ID for subtasks.",
                    },
                    "title": {"type": "string", "description": "Task title (for 'create')."},
                    "description": {
                        "type": "string",
                        "description": "Detailed task notes.",
                    },
                    "status": {
                        "type": "string",
                        "enum": ["pending", "in_progress", "done", "blocked"],
                        "description": "Task status.",
                    },
                    "priority": {
                        "type": "string",
                        "enum": ["low", "medium", "high", "critical"],
                        "description": "Task priority.",
                    },
                },
                "required": ["action"],
            },
            category="planning",
        )

    def execute(self, **params: Any) -> ToolResult:
        action = params.get("action", "list")
        now = time.time()

        try:
            with _connect() as conn:
                if action == "create":
                    title = str(params.get("title", "")).strip()
                    if not title:
                        return _err("'title' is required to create a task.")
                    desc = str(params.get("description") or "")
                    status = str(params.get("status") or "pending")
                    priority = str(params.get("priority") or "medium")
                    parent_id: Optional[int] = params.get("parent_id")
                    cur = conn.execute(
                        """
                        INSERT INTO tasks
                        (parent_id, title, description, status, priority, created_at, updated_at)
                        VALUES (?, ?, ?, ?, ?, ?, ?)
                        """,
                        (parent_id, title, desc, status, priority, now, now),
                    )
                    conn.commit()
                    return _ok({"created_id": cur.lastrowid, "title": title, "status": status})

                if action == "list":
                    status_filter = params.get("status")
                    if status_filter:
                        rows = conn.execute(
                            "SELECT * FROM tasks WHERE status = ? ORDER BY id DESC",
                            (status_filter,),
                        ).fetchall()
                    else:
                        rows = conn.execute("SELECT * FROM tasks ORDER BY id DESC").fetchall()
                    tasks: List[Dict[str, Any]] = [dict(r) for r in rows]
                    return _ok({"count": len(tasks), "tasks": tasks})

                if action == "update":
                    task_id = params.get("task_id")
                    if task_id is None:
                        return _err("'task_id' is required for update.")
                    fields: List[str] = []
                    values: List[Any] = []
                    for col in ("title", "description", "status", "priority", "parent_id"):
                        if col in params and params[col] is not None:
                            fields.append(f"{col} = ?")
                            values.append(params[col])
                    if not fields:
                        return _err("No fields provided to update.")
                    fields.append("updated_at = ?")
                    values.extend([now, int(task_id)])
                    cur = conn.execute(
                        f"UPDATE tasks SET {', '.join(fields)} WHERE id = ?", values
                    )
                    conn.commit()
                    if cur.rowcount == 0:
                        return _err(f"Task {task_id} not found.")
                    return _ok({"updated_id": int(task_id)})

                if action == "delete":
                    task_id = params.get("task_id")
                    if task_id is None:
                        return _err("'task_id' is required for delete.")
                    cur = conn.execute("DELETE FROM tasks WHERE id = ?", (int(task_id),))
                    conn.commit()
                    if cur.rowcount == 0:
                        return _err(f"Task {task_id} not found.")
                    return _ok({"deleted_id": int(task_id)})

            return _err(f"Unknown action: {action}")
        except Exception as exc:
            return _err(f"Planner error: {exc}")


@ToolRegistry.register("lesson_manage")
class LessonManageTool(BaseTool):
    """Record and recall closed-loop lessons learned from past successes and errors."""

    tool_id = "lesson_manage"

    @property
    def spec(self) -> ToolSpec:
        return ToolSpec(
            name="lesson_manage",
            description=(
                "Closed-loop self-correction memory: record lessons from errors/fixes "
                "('record') or recall relevant past lessons ('recall') before acting."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["record", "recall"],
                        "description": "Whether to record a new lesson or recall matching ones.",
                    },
                    "topic": {
                        "type": "string",
                        "description": "Tool name, domain, or error keyword.",
                    },
                    "lesson": {
                        "type": "string",
                        "description": "What worked or what to avoid next time (for 'record').",
                    },
                    "limit": {
                        "type": "integer",
                        "description": "Max lessons to return (default 5).",
                        "default": 5,
                    },
                },
                "required": ["action"],
            },
            category="memory",
        )

    def execute(self, **params: Any) -> ToolResult:
        action = params.get("action", "recall")
        topic = str(params.get("topic") or "").strip()
        limit = max(1, min(int(params.get("limit", 5)), 30))
        cfg = get_config_dir()
        cfg.mkdir(parents=True, exist_ok=True)
        db = cfg / "lessons.db"

        try:
            with sqlite3.connect(str(db), factory=_ClosingConnection) as conn:
                conn.row_factory = sqlite3.Row
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS lessons (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        topic TEXT NOT NULL,
                        lesson TEXT NOT NULL,
                        created_at REAL NOT NULL
                    )
                    """
                )
                if action == "record":
                    lesson = str(params.get("lesson") or "").strip()
                    if not topic or not lesson:
                        return ToolResult(
                            tool_name="lesson_manage",
                            content="'topic' and 'lesson' are required to record.",
                            success=False,
                        )
                    cur = conn.execute(
                        "INSERT INTO lessons (topic, lesson, created_at) VALUES (?, ?, ?)",
                        (topic, lesson, time.time()),
                    )
                    conn.commit()
                    return ToolResult(
                        tool_name="lesson_manage",
                        content=json.dumps({"recorded_id": cur.lastrowid, "topic": topic}),
                        success=True,
                    )

                if action == "recall":
                    if topic:
                        like = f"%{topic}%"
                        rows = conn.execute(
                            "SELECT * FROM lessons WHERE topic LIKE ? OR lesson LIKE ? ORDER BY id DESC LIMIT ?",
                            (like, like, limit),
                        ).fetchall()
                    else:
                        rows = conn.execute(
                            "SELECT * FROM lessons ORDER BY id DESC LIMIT ?", (limit,)
                        ).fetchall()
                    return ToolResult(
                        tool_name="lesson_manage",
                        content=json.dumps(
                            {"count": len(rows), "lessons": [dict(r) for r in rows]},
                            indent=2,
                            default=str,
                        ),
                        success=True,
                    )

            return ToolResult(
                tool_name="lesson_manage",
                content=f"Unknown action: {action}",
                success=False,
            )
        except Exception as exc:
            return ToolResult(
                tool_name="lesson_manage",
                content=f"Lesson store error: {exc}",
                success=False,
            )


__all__ = ["LessonManageTool", "PlanManageTool"]
