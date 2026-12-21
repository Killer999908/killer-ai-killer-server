"""Persona style engine: learns and adapts to the user's preferred style.

Stores style preferences (detail level, tone, humor, formality) in a local
database and updates them based on user feedback during conversation.
Everything stays on this machine.
"""

from __future__ import annotations

import os
import re
import sqlite3
import time
from pathlib import Path
from typing import Any

from killer.core.paths import get_config_dir

DB_PATH = Path(os.environ.get("KILLER_STYLE_DB", get_config_dir() / "style.db"))

_SCHEMA = """
CREATE TABLE IF NOT EXISTS style_prefs (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL,
    ts REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS style_feedback (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    feedback TEXT NOT NULL,
    ts REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS style_history (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    key TEXT NOT NULL,
    old_value TEXT,
    new_value TEXT NOT NULL,
    ts REAL NOT NULL
);
"""

_DEFAULTS = {
    "detail_level": "concise",       # concise | moderate | detailed
    "tone": "calm",                 # calm | friendly | formal
    "humor": "light",               # none | light | playful
    "formality": "direct",          # direct | polite | casual
    "code_style": "minimal",        # minimal | commented | verbose
    "response_length": "short",     # short | medium | long
}

_FEEDBACK_PATTERNS = [
    ("detail_level", "concise", re.compile(r"\b(too long|shorter|concise|brief|tldr|summary)\b", re.I)),
    ("detail_level", "detailed", re.compile(r"\b(more detail|explain more|elaborate|expand|longer)\b", re.I)),
    ("tone", "friendly", re.compile(r"\b(friendly|warmer|casual tone|less formal)\b", re.I)),
    ("tone", "formal", re.compile(r"\b(formal|professional|serious)\b", re.I)),
    ("humor", "none", re.compile(r"\b(no humor|serious|don't joke|stop joking)\b", re.I)),
    ("humor", "playful", re.compile(r"\b(funny|joke|humor|playful|lighten up)\b", re.I)),
    ("response_length", "short", re.compile(r"\b(shorter|brief|quick answer|one line)\b", re.I)),
    ("response_length", "long", re.compile(r"\b(longer|more words|detailed answer)\b", re.I)),
]


def _connect() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(DB_PATH), timeout=20)
    conn.row_factory = sqlite3.Row
    conn.executescript(_SCHEMA)
    # Seed defaults if empty
    if conn.execute("SELECT COUNT(*) FROM style_prefs").fetchone()[0] == 0:
        for k, v in _DEFAULTS.items():
            conn.execute("INSERT INTO style_prefs (key, value, ts) VALUES (?,?,?)", (k, v, time.time()))
        conn.commit()
    return conn


def get_style() -> dict[str, str]:
    """Return the current style preferences."""
    try:
        conn = _connect()
        rows = conn.execute("SELECT key, value FROM style_prefs").fetchall()
        conn.close()
        return {r["key"]: r["value"] for r in rows}
    except sqlite3.Error:
        return dict(_DEFAULTS)


def set_style(key: str, value: str) -> bool:
    """Set a single style preference."""
    try:
        conn = _connect()
        old = conn.execute("SELECT value FROM style_prefs WHERE key=?", (key,)).fetchone()
        old_val = old[0] if old else None
        conn.execute(
            "INSERT OR REPLACE INTO style_prefs (key, value, ts) VALUES (?,?,?)",
            (key, value, time.time()),
        )
        if old_val and old_val != value:
            conn.execute(
                "INSERT INTO style_history (key, old_value, new_value, ts) VALUES (?,?,?,?)",
                (key, old_val, value, time.time()),
            )
        conn.commit()
        conn.close()
        return True
    except sqlite3.Error:
        return False


def observe_feedback(text: str) -> list[str]:
    """Detect style feedback in user text and update preferences. Returns changes."""
    changes = []
    try:
        conn = _connect()
        for key, value, pat in _FEEDBACK_PATTERNS:
            if pat.search(text):
                old = conn.execute("SELECT value FROM style_prefs WHERE key=?", (key,)).fetchone()
                old_val = old[0] if old else None
                conn.execute(
                    "INSERT OR REPLACE INTO style_prefs (key, value, ts) VALUES (?,?,?)",
                    (key, value, time.time()),
                )
                if old_val and old_val != value:
                    conn.execute(
                        "INSERT INTO style_history (key, old_value, new_value, ts) VALUES (?,?,?,?)",
                        (key, old_val, value, time.time()),
                    )
                changes.append(f"{key}={value}")
        # Log the feedback
        if changes:
            conn.execute(
                "INSERT INTO style_feedback (feedback, ts) VALUES (?,?)",
                (text[:200], time.time()),
            )
        conn.commit()
        conn.close()
    except sqlite3.Error:
        pass
    return changes


def style_prompt() -> str:
    """Return a style instruction string for the system prompt."""
    style = get_style()
    parts = []
    detail = style.get("detail_level", "concise")
    if detail == "concise":
        parts.append("Keep answers short and direct.")
    elif detail == "detailed":
        parts.append("Give thorough, detailed answers.")
    else:
        parts.append("Give moderate detail.")
    tone = style.get("tone", "calm")
    if tone == "friendly":
        parts.append("Use a warm, friendly tone.")
    elif tone == "formal":
        parts.append("Use a formal, professional tone.")
    else:
        parts.append("Use a calm, direct tone.")
    humor = style.get("humor", "light")
    if humor == "none":
        parts.append("Do not use humor.")
    elif humor == "playful":
        parts.append("Use light humor when appropriate.")
    else:
        parts.append("Use minimal humor.")
    length = style.get("response_length", "short")
    if length == "short":
        parts.append("Prefer one-line or short answers.")
    elif length == "long":
        parts.append("Prefer longer, well-structured answers.")
    else:
        parts.append("Prefer medium-length answers.")
    return " ".join(parts)


def style_stats() -> dict[str, Any]:
    """Return style stats for debugging."""
    try:
        conn = _connect()
        prefs = {r["key"]: r["value"] for r in conn.execute("SELECT key, value FROM style_prefs").fetchall()}
        feedback_count = conn.execute("SELECT COUNT(*) FROM style_feedback").fetchone()[0]
        conn.close()
        return {"prefs": prefs, "feedback_count": feedback_count}
    except sqlite3.Error:
        return {"prefs": dict(_DEFAULTS), "feedback_count": 0}


def style_history(limit: int = 20) -> list[dict[str, Any]]:
    """Return recent style change history."""
    try:
        conn = _connect()
        rows = conn.execute(
            "SELECT key, old_value, new_value, ts FROM style_history ORDER BY ts DESC LIMIT ?",
            (limit,),
        ).fetchall()
        conn.close()
        return [dict(r) for r in rows]
    except sqlite3.Error:
        return []


def style_trends() -> dict[str, Any]:
    """Return style trend analysis based on history."""
    try:
        conn = _connect()
        rows = conn.execute(
            "SELECT key, new_value, COUNT(*) as c FROM style_history GROUP BY key, new_value"
        ).fetchall()
        conn.close()
        trends = {}
        for r in rows:
            trends.setdefault(r["key"], []).append({"value": r["new_value"], "count": r["c"]})
        return {"trends": trends, "total_changes": sum(r["c"] for r in rows)}
    except sqlite3.Error:
        return {"trends": {}, "total_changes": 0}


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description="Persona style engine")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("show", help="Show current style")
    s = sub.add_parser("set", help="Set a style preference")
    s.add_argument("key")
    s.add_argument("value")
    f = sub.add_parser("feedback", help="Process feedback text")
    f.add_argument("text")
    args = p.parse_args()
    if args.cmd == "show":
        print(get_style())
        print(style_prompt())
    elif args.cmd == "set":
        print("ok" if set_style(args.key, args.value) else "failed")
    elif args.cmd == "feedback":
        print(observe_feedback(args.text))
