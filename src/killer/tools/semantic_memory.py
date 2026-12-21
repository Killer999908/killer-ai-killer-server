"""Semantic memory tool - persistent vector-backed fact store with keyword fallback."""

from __future__ import annotations

import json
import logging
import math
import os
import sqlite3
from typing import Any, Dict, List, Optional

from killer.core.registry import ToolRegistry
from killer.core.types import ToolResult
from killer.tools._stubs import BaseTool, ToolSpec
try:
    from killer.connectors.embeddings import default_embedder
except ImportError:
    def default_embedder():
        return None

logger = logging.getLogger(__name__)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS memories (
    id TEXT PRIMARY KEY,
    fact TEXT NOT NULL,
    embedding BLOB,
    tags TEXT,
    created_at TEXT NOT NULL,
    source TEXT NOT NULL
);
"""


def _get_db_path() -> str:
    base = os.environ.get("KILLER_DATA_DIR", os.path.expanduser("~/.killer"))
    os.makedirs(base, exist_ok=True)
    return os.path.join(base, "semantic_memory.db")


def _init_db(db_path: str) -> None:
    conn = sqlite3.connect(db_path)
    conn.execute(_SCHEMA)
    conn.commit()
    conn.close()


_embedder = None


def _get_embedder():
    global _embedder
    if _embedder is None:
        _embedder = default_embedder()
    return _embedder


def _embed_text(text: str):
    emb = None
    try:
        e = _get_embedder()
        if e is not None:
            emb = e.embed(text)
    except Exception as exc:
        logger.warning("Embedding failed: %s", exc)
    if emb is None:
        return None
    try:
        import numpy as np
        arr = np.asarray(emb, dtype="float32")
        return arr.tobytes()
    except Exception:
        return None


def _cosine_sim(a, b):
    import numpy as np
    va = np.frombuffer(a, dtype="float32")
    vb = np.frombuffer(b, dtype="float32")
    if va.size == 0 or vb.size == 0:
        return 0.0
    denom = np.linalg.norm(va) * np.linalg.norm(vb)
    if denom == 0:
        return 0.0
    return float(np.dot(va, vb) / denom)


def _keyword_match(query, fact):
    qwords = set(query.lower().split())
    fwords = set(fact.lower().split())
    if not qwords or not fwords:
        return 0.0
    inter = qwords & fwords
    return len(inter) / math.sqrt(len(qwords) * len(fwords))


@ToolRegistry.register("semantic_memory")
class SemanticMemoryTool(BaseTool):
    tool_id = "semantic_memory"

    @property
    def spec(self):
        from killer.tools._stubs import ToolSpec
        return ToolSpec(
            name="semantic_memory",
            description="Persistent semantic memory: store facts with embeddings, recall by meaning or keyword, forget, list all.",
            parameters={
                "type": "object",
                "properties": {
                    "action": {"type": "string", "description": "store | recall | forget | list"},
                    "fact": {"type": "string", "description": "The fact text (required for store)."},
                    "query": {"type": "string", "description": "Semantic query for recall."},
                    "fact_id": {"type": "string", "description": "Memory ID to forget."},
                    "tags": {"type": "array", "items": {"type": "string"}, "description": "Optional tags."},
                },
                "required": ["action"],
            },
            category="memory",
        )

    def execute(self, **params):
        action = params.get("action", "")
        if not action:
            return ToolResult(tool_name="semantic_memory", success=False, content="No action specified")

        if action == "store":
            fact = params.get("fact", "")
            if not fact:
                return ToolResult(tool_name="semantic_memory", success=False, content="No fact provided")
            tags = params.get("tags", [])
            fact_id = os.urandom(12).hex()
            emb = _embed_text(fact)
            db_path = _get_db_path()
            _init_db(db_path)
            conn = sqlite3.connect(db_path)
            import datetime as _dt
            now = _dt.datetime.utcnow().isoformat()
            if emb is not None:
                conn.execute(
                    "INSERT INTO memories (id, fact, embedding, tags, created_at, source) VALUES (?, ?, ?, ?, ?, ?)",
                    (fact_id, fact, emb, json.dumps(tags), now, "auto-learn"),
                )
            else:
                conn.execute(
                    "INSERT INTO memories (id, fact, embedding, tags, created_at, source) VALUES (?, ?, NULL, ?, ?, ?)",
                    (fact_id, fact, json.dumps(tags), now, "auto-learn"),
                )
            conn.commit()
            conn.close()
            return ToolResult(tool_name="semantic_memory", success=True, content="Stored fact (id=%s): %s" % (fact_id, fact[:80]), metadata={"fact_id": fact_id})

        if action == "recall":
            query = params.get("query", "")
            if not query:
                return ToolResult(tool_name="semantic_memory", success=False, content="No query provided")
            db_path = _get_db_path()
            if not os.path.exists(db_path):
                return ToolResult(tool_name="semantic_memory", success=True, content="[]", metadata={"results": []})
            conn = sqlite3.connect(db_path)
            rows = conn.execute("SELECT id, fact, embedding, tags, created_at FROM memories").fetchall()
            conn.close()
            if not rows:
                return ToolResult(tool_name="semantic_memory", success=True, content="[]", metadata={"results": []})
            query_emb = _embed_text(query)
            results = []
            for row in rows:
                rid, fact_text, emb_blob, tags_json, created = row
                score = 0.0
                if query_emb is not None and emb_blob is not None:
                    score = _cosine_sim(query_emb, emb_blob)
                if score == 0.0:
                    score = _keyword_match(query, fact_text)
                if score > 0.0:
                    results.append({"id": rid, "fact": fact_text, "similarity": round(score, 4), "tags": json.loads(tags_json) if tags_json else [], "created": created})
            results.sort(key=lambda r: r["similarity"], reverse=True)
            answer = json.dumps([r["fact"] for r in results])
            return ToolResult(tool_name="semantic_memory", success=True, content=answer, metadata={"results": results})

        if action == "forget":
            fact_id = params.get("fact_id", "")
            if not fact_id:
                return ToolResult(tool_name="semantic_memory", success=False, content="No fact_id provided")
            db_path = _get_db_path()
            if not os.path.exists(db_path):
                return ToolResult(tool_name="semantic_memory", success=False, content="No memories database found")
            conn = sqlite3.connect(db_path)
            cur = conn.execute("SELECT id FROM memories WHERE id = ?", (fact_id,))
            if cur.fetchone():
                conn.execute("DELETE FROM memories WHERE id = ?", (fact_id,))
                conn.commit()
                conn.close()
                return ToolResult(tool_name="semantic_memory", success=True, content="Forgot fact %s" % fact_id)
            conn.close()
            return ToolResult(tool_name="semantic_memory", success=False, content="Fact %s not found" % fact_id)

        if action == "list":
            db_path = _get_db_path()
            if not os.path.exists(db_path):
                return ToolResult(tool_name="semantic_memory", success=True, content="[]")
            conn = sqlite3.connect(db_path)
            rows = conn.execute("SELECT id, fact, created_at FROM memories").fetchall()
            conn.close()
            if not rows:
                return ToolResult(tool_name="semantic_memory", success=True, content="[]")
            items = ["[%s] %s..." % (r[0], r[1][:60]) for r in rows]
            return ToolResult(tool_name="semantic_memory", success=True, content="\n".join(items))

        return ToolResult(tool_name="semantic_memory", success=False, content="Unknown action: %s" % action)


__all__ = ["SemanticMemoryTool"]
