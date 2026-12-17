"""Unified memory layer: single search interface over all memory sources.

Combines personal facts, study sessions, user-remembered facts, and context
index into one searchable store with relevance ranking.
Everything stays on this machine.
"""

from __future__ import annotations

import os
import sqlite3
import time
from pathlib import Path
from typing import Any

DB_PATH = Path(os.environ.get("ULTRON_UNIFIED_MEM_DB", Path.home() / ".openjarvis" / "unified_mem.db"))

_SCHEMA = """
CREATE TABLE IF NOT EXISTS memory_items (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    source TEXT NOT NULL,
    content TEXT NOT NULL,
    tags TEXT,
    ts REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_memory_items_source ON memory_items(source);
CREATE INDEX IF NOT EXISTS idx_memory_items_ts ON memory_items(ts);
"""

_DEFAULTS = {
    "detail_level": "concise",
    "tone": "calm",
}


def _connect() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(DB_PATH), timeout=20)
    conn.row_factory = sqlite3.Row
    conn.executescript(_SCHEMA)
    return conn


def add_item(source: str, content: str, tags: str = "") -> bool:
    """Add a memory item."""
    try:
        conn = _connect()
        conn.execute(
            "INSERT INTO memory_items (source, content, tags, ts) VALUES (?,?,?,?)",
            (source, content[:2000], tags, time.time()),
        )
        conn.commit()
        conn.close()
        return True
    except sqlite3.Error:
        return False


def search_items(query: str, limit: int = 15, decay_days: float = 30.0) -> list[dict[str, Any]]:
    """Search memory items by keyword with relevance ranking and decay.

    Results are scored by: keyword match count + recency bonus - decay.
    """
    try:
        conn = _connect()
        rows = conn.execute(
            "SELECT source, content, tags, ts FROM memory_items WHERE content LIKE ?",
            (f"%{query}%",),
        ).fetchall()
        conn.close()
        now = time.time()
        scored = []
        for r in rows:
            content = r["content"]
            # Keyword match count
            q_lower = query.lower()
            match_count = content.lower().count(q_lower)
            # Recency bonus (newer = higher)
            age_days = (now - r["ts"]) / 86400.0
            recency = max(0, 1.0 - (age_days / decay_days))
            # Combined score
            score = match_count + recency * 0.5
            scored.append(
                {
                    "source": r["source"],
                    "text": r["content"],
                    "tags": r["tags"],
                    "ts": r["ts"],
                    "score": round(score, 3),
                }
            )
        # Sort by score descending
        scored.sort(key=lambda x: x["score"], reverse=True)
        return scored[:limit]
    except sqlite3.Error:
        return []


def recent_items(limit: int = 20) -> list[dict[str, Any]]:
    """Return most recent memory items."""
    try:
        conn = _connect()
        rows = conn.execute(
            "SELECT source, content, tags, ts FROM memory_items ORDER BY ts DESC LIMIT ?",
            (limit,),
        ).fetchall()
        conn.close()
        return [{"source": r["source"], "text": r["content"], "tags": r["tags"]} for r in rows]
    except sqlite3.Error:
        return []


def search_unified(query: str, limit: int = 20) -> list[dict[str, Any]]:
    """Search all memory sources and return combined results with source labels."""
    results = []
    # Search unified items
    results.extend(search_items(query, limit))

    # Search personal memory
    try:
        import sys
        from pathlib import Path

        for root in (Path(__file__).resolve().parents[4], Path.home() / "SuperKiller" / "merged"):
            if (root / "superkiller").is_dir():
                if str(root) not in sys.path:
                    sys.path.insert(0, str(root))
                break
        from superkiller.bridge import killer_search

        for r in killer_search(query, 5):
            results.append({"source": "personal", "text": r})
    except Exception:
        pass

    # Search context index
    try:
        from killer.server import context_index

        for r in context_index.search_context(query, 5):
            results.append({"source": "context", "text": r.get("snippet", "")})
    except Exception:
        pass

    # Search study sessions
    try:
        from killer.server import study_tool

        for s in study_tool.list_sessions(5):
            if query.lower() in (s.get("query", "") + " " + (s.get("summary") or "")).lower():
                results.append({"source": "study", "text": s.get("summary", s.get("query", ""))})
    except Exception:
        pass

    # Deduplicate
    seen = set()
    out = []
    for r in results:
        key = (r.get("source", ""), r.get("text", "")[:100])
        if key not in seen:
            seen.add(key)
            out.append(r)
    return out[:limit]


def ingest_conversation_summary(conv_id: str, messages: list, summary: str) -> bool:
    """Ingest a conversation summary into unified memory."""
    return add_item("conversation", summary, conv_id)


def ingest_tool_result(tool_name: str, result: str) -> bool:
    """Ingest a tool result into unified memory."""
    return add_item("tool", f"{tool_name}: {result}", tool_name)


def decay_old(max_age_days: float = 90.0) -> int:
    """Remove items older than max_age_days. Returns count removed."""
    try:
        conn = _connect()
        cutoff = time.time() - (max_age_days * 86400)
        n = conn.execute("DELETE FROM memory_items WHERE ts < ?", (cutoff,)).rowcount
        conn.commit()
        conn.close()
        return n
    except sqlite3.Error:
        return 0


def get_stats() -> dict[str, Any]:
    """Return unified memory stats."""
    try:
        conn = _connect()
        total = conn.execute("SELECT COUNT(*) FROM memory_items").fetchone()[0]
        by_source = conn.execute("SELECT source, COUNT(*) as c FROM memory_items GROUP BY source").fetchall()
        conn.close()
        return {"total": total, "by_source": {r["source"]: r["c"] for r in by_source}}
    except sqlite3.Error:
        return {"total": 0, "by_source": {}}


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description="Unified memory layer")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("stats", help="Show stats")
    s = sub.add_parser("search", help="Search unified memory")
    s.add_argument("query")
    s.add_argument("--limit", type=int, default=20)
    args = p.parse_args()
    if args.cmd == "stats":
        import json
        print(json.dumps(get_stats(), indent=2))
    elif args.cmd == "search":
        import json
        print(json.dumps(search_unified(args.query, args.limit), indent=2))
