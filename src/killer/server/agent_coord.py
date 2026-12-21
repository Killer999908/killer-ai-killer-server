"""Agent coordination: minimal shared-state layer for inter-agent messages.

Provides a simple key-value store that different agent components (calendar,
voice, system health) can read and write. Everything stays on this machine.
No network calls.
"""

from __future__ import annotations

import os
import sqlite3
import time
from pathlib import Path
from typing import Any

from killer.core.paths import get_config_dir

DB_PATH = Path(os.environ.get("KILLER_COORD_DB", get_config_dir() / "coord.db"))

_SCHEMA = """
CREATE TABLE IF NOT EXISTS shared_state (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL,
    owner TEXT NOT NULL DEFAULT '',
    ts REAL NOT NULL
);
"""

_DEFAULT_KEYS = {
    "agent:last_voice_cmd": "",
    "agent:voice_state": "idle",
    "agent:last_system_health": "",
}


def _connect() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(DB_PATH), timeout=20)
    conn.row_factory = sqlite3.Row
    conn.executescript(_SCHEMA)
    # Seed defaults if empty
    if conn.execute("SELECT COUNT(*) FROM shared_state").fetchone()[0] == 0:
        for k, v in _DEFAULT_KEYS.items():
            conn.execute(
                "INSERT INTO shared_state (key, value, ts) VALUES (?,?,?)", (k, v, time.time())
            )
        conn.commit()
    return conn


def set_state(key: str, value: str, owner: str = "") -> bool:
    """Set a shared state value."""
    try:
        conn = _connect()
        conn.execute(
            "INSERT OR REPLACE INTO shared_state (key, value, owner, ts) VALUES (?,?,?,?)",
            (key, value, owner, time.time()),
        )
        conn.commit()
        conn.close()
        return True
    except sqlite3.Error:
        return False


def get_state(key: str, default: str = "") -> str:
    """Get a shared state value."""
    try:
        conn = _connect()
        row = conn.execute("SELECT value FROM shared_state WHERE key=?", (key,)).fetchone()
        conn.close()
        return row[0] if row else default
    except sqlite3.Error:
        return default


def get_all_state() -> dict[str, str]:
    """Return all shared state."""
    try:
        conn = _connect()
        rows = conn.execute("SELECT key, value FROM shared_state").fetchall()
        conn.close()
        return {r["key"]: r["value"] for r in rows}
    except sqlite3.Error:
        return {}


def clear_state(owner: str = "") -> int:
    """Clear state for a given owner."""
    try:
        conn = _connect()
        n = 0
        if owner:
            n = conn.execute("DELETE FROM shared_state WHERE owner=?", (owner,)).rowcount
        else:
            n = conn.execute("DELETE FROM shared_state").rowcount
        conn.commit()
        conn.close()
        return n
    except sqlite3.Error:
        return 0


def watch_state(key: str, callback) -> None:
    """Register a callback for a key (simple in-process watch)."""

    # This is a no-op in the basic version; watchers can poll get_state.
    pass


def sync_voice_state() -> None:
    """Sync current voice state to shared state."""
    try:
        from killer.server import voice_state

        set_state("agent:voice_state", voice_state.get_state(), owner="voice")
    except Exception:
        pass


def sync_system_health() -> None:
    """Sync system health metrics to shared state."""
    try:
        import shutil

        total, used, free = shutil.disk_usage("/")
        free_gb = free / (1024**3)
        try:
            with open("/proc/meminfo") as f:
                lines = f.readlines()
            mem_total = int(lines[0].split()[1])
            mem_avail = int(lines[2].split()[1])
            mem_pct = (mem_avail / mem_total * 100) if mem_total > 0 else 0
        except (FileNotFoundError, IndexError):
            mem_pct = 0
        health = f"disk_free_gb={free_gb:.1f} mem_avail_pct={mem_pct:.1f}"
        set_state("agent:last_system_health", health, owner="system")
    except Exception:
        pass


def sync_calendar_events() -> None:
    """Sync today's calendar events to shared state."""
    try:
        from killer.server import assistant_tools

        events = assistant_tools.calendar_events("today", 1)
        summary = ", ".join(
            f"{e.get('title', '')} @ {e.get('when', '')}" for e in (events or [])
        )
        set_state("agent:calendar_today", summary, owner="calendar")
    except Exception:
        pass


def sync_all_agents() -> None:
    """Sync all agent states in one call."""
    sync_voice_state()
    sync_system_health()
    sync_calendar_events()


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description="Agent coordination")
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("set", help="Set a shared value")
    s.add_argument("key")
    s.add_argument("value")
    s.add_argument("--owner", default="")
    g = sub.add_parser("get", help="Get a shared value")
    g.add_argument("key")
    sub.add_parser("all", help="Get all shared values")
    sub.add_parser("clear", help="Clear all shared values")
    args = p.parse_args()
    if args.cmd == "set":
        print("ok" if set_state(args.key, args.value, args.owner) else "failed")
    elif args.cmd == "get":
        print(get_state(args.key))
    elif args.cmd == "all":
        print(get_all_state())
    elif args.cmd == "clear":
        print("cleared", clear_state())

