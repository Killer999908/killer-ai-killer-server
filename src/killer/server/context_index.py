"""On-device context index: a simple local retrieval layer over text files.

Scans a directory for text files (markdown, code, notes), chunks them into
small pieces, and stores them in a SQLite FTS table so the agent can recall
your own material (notes, docs, papers, code) during answers.

Everything stays on this machine. No network calls are made.
"""

from __future__ import annotations

import hashlib
import os
import re
import sqlite3
import time
from pathlib import Path
from typing import Any

# Default directory to index: the user's notes folder if it exists, else home.
_DEFAULT_ROOT = os.environ.get(
    "ULTRON_CONTEXT_ROOT",
    str(Path.home() / "Documents"),
)
DB_PATH = Path(os.environ.get("ULTRON_CONTEXT_DB", Path.home() / ".openjarvis" / "context.db"))

# File types we index
_TEXT_EXT = {".md", ".txt", ".py", ".js", ".ts", ".html", ".css", ".json", ".yaml", ".yml", ".toml", ".rst", ".log"}
_MAX_FILE_SIZE = 200_000  # skip huge files
_CHUNK_SIZE = 800  # chars per chunk

_SCHEMA = """
CREATE TABLE IF NOT EXISTS chunks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    path TEXT NOT NULL,
    chunk_idx INTEGER NOT NULL,
    content TEXT NOT NULL,
    hash TEXT UNIQUE
);
CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(content, content='chunks', content_rowid='id');
CREATE TRIGGER IF NOT EXISTS chunks_ai AFTER INSERT ON chunks BEGIN
    INSERT INTO chunks_fts(rowid, content) VALUES (new.id, new.content);
END;
CREATE TRIGGER IF NOT EXISTS chunks_ad AFTER DELETE ON chunks BEGIN
    INSERT INTO chunks_fts(chunks_fts, rowid, content) VALUES ('delete', old.id, old.content);
END;
"""


def _connect() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(DB_PATH), timeout=20)
    conn.row_factory = sqlite3.Row
    conn.executescript(_SCHEMA)
    return conn


def _chunk_text(text: str, size: int = _CHUNK_SIZE) -> list[str]:
    """Split text into overlapping chunks, preferring sentence boundaries."""
    # First try to split by paragraphs
    paragraphs = re.split(r"\n\n+", text)
    chunks = []
    current = ""
    for para in paragraphs:
        para = para.strip()
        if not para:
            continue
        if len(current) + len(para) + 2 <= size:
            current = (current + "\n\n" + para).strip() if current else para
        else:
            if current:
                chunks.append(current)
            # If paragraph is too long, split by sentences
            if len(para) > size:
                sentences = re.split(r"(?<=[.!?])\s+", para)
                sub = ""
                for sent in sentences:
                    if len(sub) + len(sent) + 1 <= size:
                        sub = (sub + " " + sent).strip() if sub else sent
                    else:
                        if sub:
                            chunks.append(sub)
                        sub = sent
                if sub:
                    chunks.append(sub)
                current = ""
            else:
                current = para
    if current:
        chunks.append(current)
    # Ensure no empty chunks and deduplicate
    seen = set()
    out = []
    for c in chunks:
        c = c.strip()
        if c and c not in seen:
            seen.add(c)
            out.append(c)
    return out


def _file_hash(path: str, mtime: float) -> str:
    return hashlib.sha256(f"{path}:{mtime}".encode()).hexdigest()


def index_directory(root: str | None = None, max_files: int = 500, incremental: bool = True) -> dict[str, Any]:
    """Index text files under root into the local context DB.

    Returns a summary dict with files indexed and chunks stored.
    When incremental=True, only re-indexes files whose mtime changed.
    """
    root = root or _DEFAULT_ROOT
    root_path = Path(root).expanduser()
    if not root_path.is_dir():
        return {"error": f"directory not found: {root}", "files": 0, "chunks": 0}

    conn = _connect()
    files_indexed = 0
    chunks_stored = 0
    files_skipped = 0

    for fpath in root_path.rglob("*"):
        if not fpath.is_file():
            continue
        if fpath.suffix.lower() not in _TEXT_EXT:
            continue
        if fpath.stat().st_size > _MAX_FILE_SIZE:
            continue
        if files_indexed >= max_files:
            break

        try:
            mtime = fpath.stat().st_mtime
            file_hash = _file_hash(str(fpath), mtime)
            # Check if already indexed (same path + same file hash prefix)
            stored = conn.execute(
                "SELECT hash FROM chunks WHERE path=? LIMIT 1", (str(fpath),)
            ).fetchone()
            if stored and stored[0].startswith(file_hash[:12]):
                files_skipped += 1
                continue
            # Remove old chunks for this file
            conn.execute("DELETE FROM chunks WHERE path=?", (str(fpath),))

            text = fpath.read_text(encoding="utf-8", errors="ignore")
            if not text.strip():
                continue

            chunks = _chunk_text(text)
            for idx, chunk in enumerate(chunks):
                h = file_hash[:12] + ":" + hashlib.sha256(f"{file_hash}:{idx}".encode()).hexdigest()[:20]
                try:
                    conn.execute(
                        "INSERT OR IGNORE INTO chunks (path, chunk_idx, content, hash) VALUES (?,?,?,?)",
                        (str(fpath), idx, chunk, h),
                    )
                    chunks_stored += 1
                except sqlite3.Error:
                    pass

            files_indexed += 1
        except (OSError, UnicodeDecodeError):
            continue

    conn.commit()
    conn.close()
    return {"root": str(root_path), "files": files_indexed, "chunks": chunks_stored, "skipped": files_skipped}


def search_context(query: str, limit: int = 5, auto_index: bool = True) -> list[dict[str, Any]]:
    """Search indexed context for chunks matching query.

    If auto_index is True and the index is empty, automatically index the
    default directory first.
    """
    if not query.strip():
        return []
    # Auto-index if empty
    if auto_index:
        try:
            stats = context_stats()
            if stats.get("chunks", 0) == 0:
                index_directory()
        except Exception:
            pass
    try:
        conn = _connect()
        rows = conn.execute(
            "SELECT path, content FROM chunks_fts WHERE chunks_fts MATCH ? LIMIT ?",
            (query, max(1, int(limit))),
        ).fetchall()
        conn.close()
        return [{"path": r["path"], "snippet": r["content"][:300]} for r in rows]
    except sqlite3.Error:
        # Fallback to LIKE
        try:
            conn = _connect()
            rows = conn.execute(
                "SELECT path, content FROM chunks WHERE content LIKE ? LIMIT ?",
                (f"%{query}%", max(1, int(limit))),
            ).fetchall()
            conn.close()
            return [{"path": r["path"], "snippet": r["content"][:300]} for r in rows]
        except sqlite3.Error:
            return []


def context_stats() -> dict[str, Any]:
    """Return stats about the indexed context."""
    try:
        conn = _connect()
        files = conn.execute("SELECT COUNT(DISTINCT path) FROM chunks").fetchone()[0]
        chunks = conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
        conn.close()
        return {"files": files, "chunks": chunks, "db": str(DB_PATH)}
    except sqlite3.Error:
        return {"files": 0, "chunks": 0, "db": str(DB_PATH)}


def clear_index() -> int:
    """Clear all indexed context."""
    try:
        conn = _connect()
        n = conn.execute("DELETE FROM chunks").rowcount
        conn.execute("DELETE FROM chunks_fts")
        conn.commit()
        conn.close()
        return n
    except sqlite3.Error:
        return 0


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description="On-device context index")
    sub = p.add_subparsers(dest="cmd", required=True)
    i = sub.add_parser("index", help="Index a directory")
    i.add_argument("root", nargs="?", default=_DEFAULT_ROOT)
    s = sub.add_parser("search", help="Search indexed context")
    s.add_argument("query")
    s.add_argument("--limit", type=int, default=5)
    sub.add_parser("stats", help="Show index stats")
    c = sub.add_parser("clear", help="Clear index")
    args = p.parse_args()
    if args.cmd == "index":
        print(index_directory(args.root))
    elif args.cmd == "search":
        for r in search_context(args.query, args.limit):
            print(r["path"], ":", r["snippet"][:120])
    elif args.cmd == "stats":
        print(context_stats())
    elif args.cmd == "clear":
        print("cleared", clear_index(), "chunks")
