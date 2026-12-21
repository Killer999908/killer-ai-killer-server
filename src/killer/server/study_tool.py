"""Study tool: multi-step research with checkpoints and user review.

Plans searches, gathers results, summarizes, saves summary as memory fact.
Supports checkpoints for long sessions and user review after each round.

Everything stays on this machine. Uses the cloud model for heavy reasoning,
then saves the summary locally.
"""

from __future__ import annotations

import json
import os
import re
import sqlite3
import time
from pathlib import Path
from typing import Any, Optional

from killer.core.paths import get_config_dir

DB_PATH = Path(os.environ.get("KILLER_STUDY_DB", get_config_dir() / "study.db"))

_SCHEMA = """
CREATE TABLE IF NOT EXISTS study_sessions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    query TEXT NOT NULL,
    started REAL NOT NULL,
    status TEXT NOT NULL DEFAULT 'planning',
    summary TEXT,
    completed REAL,
    user_feedback TEXT,
    checkpoints TEXT
);
"""


def _connect() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(DB_PATH), timeout=20)
    conn.row_factory = sqlite3.Row
    conn.executescript(_SCHEMA)
    return conn


def start_session(query: str) -> int:
    """Start a new study session. Returns session id."""
    try:
        conn = _connect()
        cid = conn.execute(
            "INSERT INTO study_sessions (query, started, status) VALUES (?,?,?)",
            (query, time.time(), "planning"),
        ).lastrowid
        conn.commit()
        conn.close()
        return cid
    except sqlite3.Error:
        return -1


def get_session(sid: int) -> Optional[dict]:
    """Get a study session by id."""
    try:
        conn = _connect()
        row = conn.execute("SELECT * FROM study_sessions WHERE id=?", (sid,)).fetchone()
        conn.close()
        return dict(row) if row else None
    except sqlite3.Error:
        return None


def update_session(sid: int, **kwargs) -> bool:
    """Update a study session."""
    try:
        conn = _connect()
        sets = ", ".join(f"{k}=?" for k in kwargs)
        vals = list(kwargs.values()) + [sid]
        conn.execute(f"UPDATE study_sessions SET {sets} WHERE id=?", vals)
        conn.commit()
        conn.close()
        return True
    except sqlite3.Error:
        return False


def list_sessions(limit: int = 10) -> list[dict]:
    """List recent study sessions."""
    try:
        conn = _connect()
        rows = conn.execute(
            "SELECT id, query, status, started, completed FROM study_sessions ORDER BY started DESC LIMIT ?",
            (limit,),
        ).fetchall()
        conn.close()
        return [dict(r) for r in rows]
    except sqlite3.Error:
        return []


def save_summary(sid: int, summary: str, user_feedback: str = "") -> bool:
    """Save a summary and optional user feedback for a session."""
    try:
        conn = _connect()
        conn.execute(
            "UPDATE study_sessions SET summary=?, completed=?, user_feedback=?, status='completed' WHERE id=?",
            (summary, time.time(), user_feedback, sid),
        )
        conn.commit()
        conn.close()
        return True
    except sqlite3.Error:
        return False


def record_feedback(sid: int, feedback: str) -> bool:
    """Record user feedback for a study session."""
    return update_session(sid, user_feedback=feedback)


def add_checkpoint(sid: int, checkpoint: dict) -> bool:
    """Add a checkpoint to a study session."""
    try:
        conn = _connect()
        row = conn.execute("SELECT checkpoints FROM study_sessions WHERE id=?", (sid,)).fetchone()
        existing = []
        if row and row["checkpoints"]:
            try:
                existing = json.loads(row["checkpoints"])
            except json.JSONDecodeError:
                existing = []
        existing.append(checkpoint)
        conn.execute(
            "UPDATE study_sessions SET checkpoints=? WHERE id=?",
            (json.dumps(existing), sid),
        )
        conn.commit()
        conn.close()
        return True
    except sqlite3.Error:
        return False


def get_checkpoints(sid: int) -> list[dict]:
    """Get checkpoints for a study session."""
    try:
        conn = _connect()
        row = conn.execute("SELECT checkpoints FROM study_sessions WHERE id=?", (sid,)).fetchone()
        conn.close()
        if row and row["checkpoints"]:
            return json.loads(row["checkpoints"])
        return []
    except (sqlite3.Error, json.JSONDecodeError):
        return []


def get_stored_stats() -> dict[str, Any]:
    """Return study stats."""
    try:
        conn = _connect()
        total = conn.execute("SELECT COUNT(*) FROM study_sessions").fetchone()[0]
        completed = conn.execute("SELECT COUNT(*) FROM study_sessions WHERE status='completed'").fetchone()[0]
        conn.close()
        return {"total_sessions": total, "completed": completed}
    except sqlite3.Error:
        return {"total_sessions": 0, "completed": 0}


def plan_search(query: str, max_steps: int = 3) -> dict[str, Any]:
    """Plan a search sequence for a study query.

    Returns a plan dict with steps and expected outputs.
    """
    steps = []
    q = query.strip()[:200]
    # Break query into sub-questions by splitting on commas or "and"
    parts = [p.strip() for p in re.split(r"[,;]|\band\b", q) if p.strip()]
    if not parts:
        parts = [q]

    for i, part in enumerate(parts[:max_steps]):
        steps.append(
            {
                "step": i + 1,
                "question": part[:150],
                "type": "search" if i < len(parts) - 1 else "summarize",
            }
        )

    return {"query": q, "steps": steps, "max_steps": max_steps}


def _cloud_chat(messages: list[dict[str, Any]], timeout: float = 60) -> str:
    """Call OmniRoute cloud model, fall back to local if offline."""
    import httpx

    OMNIROUTE = os.environ.get("OMNIROUTE_URL", "http://127.0.0.1:20128").rstrip("/")
    CLOUD_MODEL = os.environ.get("CLOUD_MODEL", "killer-free")
    LOCAL_URL = os.environ.get("OLLAMA_HOST", "http://localhost:11434").rstrip("/")
    LOCAL_MODEL = os.environ.get("OMNIROUTE_LOCAL_FALLBACK", "llama3.2:1b")

    # Check online
    try:
        import socket

        with socket.create_connection(("1.1.1.1", 443), timeout=2):
            online = True
    except OSError:
        online = False

    if not online:
        # Local fallback
        prompt = "\n".join(f"{m.get('role', 'user')}: {m.get('content', '')}" for m in messages)
        try:
            r = httpx.post(
                f"{LOCAL_URL}/api/generate",
                json={"model": LOCAL_MODEL, "prompt": prompt, "stream": False},
                timeout=120,
            )
            r.raise_for_status()
            return r.json().get("response", "")
        except Exception:
            return ""

    try:
        body = {
            "model": CLOUD_MODEL,
            "messages": messages,
            "max_tokens": 700,
            "reasoning_effort": "none",
        }
        r = httpx.post(f"{OMNIROUTE}/v1/chat/completions", json=body, timeout=timeout)
        r.raise_for_status()
        return r.json()["choices"][0]["message"].get("content", "")
    except Exception:
        return ""


def run_study_cycle(query: str, max_rounds: int = 3, checkpoint_callback=None) -> dict[str, Any]:
    """Run one complete study cycle: plan -> gather -> summarize -> save.

    Supports checkpoints after each round and user review.
    Returns a dict with session_id, findings, summary, and checkpoint info.
    """
    session_id = start_session(query)
    if session_id < 0:
        return {"error": "could not start session"}

    plan = plan_search(query, max_steps=max_rounds)
    update_session(session_id, status="planning", summary=json.dumps(plan))

    findings = []
    for i, step in enumerate(plan["steps"]):
        q = step["question"]
        # Perform web search
        try:
            from ddgs import DDGS

            hits = DDGS().text(q, max_results=5)
            result_text = "\n".join(
                f"- {h.get('title', '')}: {h.get('body', '')[:200]}" for h in (hits or [])
            )
            if not result_text:
                result_text = "(no results)"
        except Exception as e:
            result_text = f"(search failed: {e})"

        findings.append({"step": i + 1, "question": q, "results": result_text})

        # Checkpoint after each round
        checkpoint = {
            "round": i + 1,
            "question": q,
            "results_count": len(result_text.split("\n")),
            "ts": time.time(),
        }
        add_checkpoint(session_id, checkpoint)

        if checkpoint_callback:
            checkpoint_callback(checkpoint, findings[-1])

        update_session(session_id, status=f"round_{i + 1}_complete")

    # Summarize findings with cloud model
    findings_text = "\n\n".join(
        f"Query: {f['question']}\n{f['results']}" for f in findings
    )
    summary_prompt = (
        f"Summarize these research findings about '{query}' into a clear, "
        f"concise answer with key facts and sources. Be factual and brief.\n\n"
        f"{findings_text}"
    )
    try:
        summary = _cloud_chat([{"role": "user", "content": summary_prompt}])
        if not summary:
            summary = findings_text[:500]
    except Exception:
        summary = findings_text[:500]

    # Save summary
    save_summary(session_id, summary)

    # Also save as memory fact
    try:
        import sqlite3 as _sq

        mem_db = get_config_dir() / "killer_memory.db"
        if mem_db.exists():
            conn = _sq.connect(str(mem_db))
            fact = f"Study: {query} - {summary[:200]}"
            conn.execute(
                "INSERT OR IGNORE INTO facts (fact, ts) VALUES (?,?)",
                (fact, time.time()),
            )
            conn.commit()
            conn.close()
    except Exception:
        pass

    # Also ingest into unified memory
    try:
        from killer.server import unified_memory

        unified_memory.add_item("study", summary, query)
    except Exception:
        pass

    return {
        "session_id": session_id,
        "plan": plan,
        "findings": findings,
        "summary": summary,
        "checkpoints": get_checkpoints(session_id),
    }


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description="Study tool")
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("run", help="Run a study cycle")
    s.add_argument("query")
    s.add_argument("--rounds", type=int, default=3)
    sub.add_parser("list", help="List sessions")
    sub.add_parser("stats", help="Show stats")
    args = p.parse_args()
    if args.cmd == "run":
        result = run_study_cycle(args.query, max_rounds=args.rounds)
        print(json.dumps(result, indent=2, default=str))
    elif args.cmd == "list":
        print(json.dumps(list_sessions(), indent=2, default=str))
    elif args.cmd == "stats":
        print(json.dumps(get_stored_stats(), indent=2))
