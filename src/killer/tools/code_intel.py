"""Codebase & AST intelligence tools — fast code search, symbol outline, and file discovery."""

from __future__ import annotations

import ast
import fnmatch
import json
import os
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any, Dict, List

from killer.core.registry import ToolRegistry
from killer.core.types import ToolResult
from killer.security.file_policy import is_sensitive_file
from killer.tools._stubs import BaseTool, ToolSpec

_IGNORE_DIRS = {
    ".git",
    "node_modules",
    "target",
    ".venv",
    "venv",
    "__pycache__",
    ".pytest_cache",
    ".ruff_cache",
    "dist",
    "build",
}


def _ok(tool_name: str, data: Any) -> ToolResult:
    content = data if isinstance(data, str) else json.dumps(data, indent=2, default=str)
    return ToolResult(tool_name=tool_name, content=content, success=True)


def _err(tool_name: str, message: str) -> ToolResult:
    return ToolResult(tool_name=tool_name, content=message, success=False)


@ToolRegistry.register("code_search")
class CodeSearchTool(BaseTool):
    """Search source code using regex or literal text across a project directory."""

    tool_id = "code_search"

    @property
    def spec(self) -> ToolSpec:
        return ToolSpec(
            name="code_search",
            description=(
                "Fast regex or literal search across source files, automatically "
                "skipping .git, node_modules, target, .venv, and __pycache__."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "pattern": {"type": "string", "description": "Regex or text pattern."},
                    "path": {
                        "type": "string",
                        "description": "Root directory or file to search (default '.').",
                        "default": ".",
                    },
                    "glob": {
                        "type": "string",
                        "description": "Optional filename glob filter (e.g. '*.py').",
                    },
                    "max_results": {
                        "type": "integer",
                        "description": "Maximum matches to return (default 50).",
                        "default": 50,
                    },
                },
                "required": ["pattern"],
            },
            category="code",
        )

    def execute(self, **params: Any) -> ToolResult:
        pattern = str(params.get("pattern", ""))
        if not pattern:
            return _err("code_search", "'pattern' must not be empty.")
        root = Path(params.get("path") or ".").expanduser().resolve()
        if not root.exists():
            return _err("code_search", f"Path does not exist: {root}")
        if is_sensitive_file(root):
            return _err("code_search", "Access denied: path is a sensitive file.")
        glob_pat = params.get("glob")
        max_results = max(1, min(int(params.get("max_results", 50)), 200))

        rg = shutil.which("rg")
        if rg:
            cmd = [rg, "--json", "--max-count", "5", pattern, str(root)]
            if glob_pat:
                cmd.extend(["--glob", str(glob_pat)])
            res = subprocess.run(cmd, capture_output=True, text=True, timeout=15)
            matches: List[Dict[str, Any]] = []
            for line in res.stdout.splitlines():
                try:
                    ev = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if ev.get("type") == "match":
                    d = ev["data"]
                    if is_sensitive_file(d["path"]["text"]):
                        continue
                    matches.append(
                        {
                            "file": d["path"]["text"],
                            "line": d["line_number"],
                            "text": d["lines"]["text"].rstrip("\n")[:240],
                        }
                    )
                    if len(matches) >= max_results:
                        break
            return _ok("code_search", {"count": len(matches), "matches": matches})

        # Pure-Python fallback
        try:
            rx = re.compile(pattern)
        except re.error as exc:
            return _err("code_search", f"Invalid regex: {exc}")

        matches = []
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = [d for d in dirnames if d not in _IGNORE_DIRS]
            for fname in filenames:
                if glob_pat and not fnmatch.fnmatch(fname, str(glob_pat)):
                    continue
                fpath = Path(dirpath) / fname
                if is_sensitive_file(fpath):
                    continue
                try:
                    if fpath.stat().st_size > 1_000_000:
                        continue
                    text = fpath.read_text(encoding="utf-8", errors="ignore")
                except OSError:
                    continue
                for idx, line in enumerate(text.splitlines(), 1):
                    if rx.search(line):
                        matches.append(
                            {
                                "file": str(fpath),
                                "line": idx,
                                "text": line[:240],
                            }
                        )
                        if len(matches) >= max_results:
                            return _ok(
                                "code_search", {"count": len(matches), "matches": matches}
                            )
        return _ok("code_search", {"count": len(matches), "matches": matches})


@ToolRegistry.register("code_outline")
class CodeOutlineTool(BaseTool):
    """Extract classes, functions, methods, and line numbers from a source file."""

    tool_id = "code_outline"

    @property
    def spec(self) -> ToolSpec:
        return ToolSpec(
            name="code_outline",
            description=(
                "Extract structural symbol outline (classes, functions, methods, "
                "signatures, line numbers) from a Python or other source file."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "file_path": {"type": "string", "description": "Path to source file."},
                },
                "required": ["file_path"],
            },
            category="code",
        )

    def execute(self, **params: Any) -> ToolResult:
        fpath = Path(str(params.get("file_path", ""))).expanduser()
        if is_sensitive_file(fpath):
            return _err("code_outline", "Access denied: file is sensitive.")
        if not fpath.is_file():
            return _err("code_outline", f"File not found: {fpath}")
        try:
            source = fpath.read_text(encoding="utf-8", errors="replace")
        except OSError as exc:
            return _err("code_outline", f"Could not read file: {exc}")

        if fpath.suffix == ".py":
            try:
                tree = ast.parse(source, filename=str(fpath))
            except SyntaxError as exc:
                return _err("code_outline", f"Python syntax error: {exc}")
            symbols: List[Dict[str, Any]] = []
            for node in tree.body:
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    args = [a.arg for a in node.args.args]
                    symbols.append(
                        {
                            "kind": "async_function"
                            if isinstance(node, ast.AsyncFunctionDef)
                            else "function",
                            "name": node.name,
                            "args": args,
                            "line": node.lineno,
                            "end_line": getattr(node, "end_lineno", node.lineno),
                            "doc": (ast.get_docstring(node) or "").splitlines()[0]
                            if ast.get_docstring(node)
                            else "",
                        }
                    )
                elif isinstance(node, ast.ClassDef):
                    methods = [
                        {
                            "name": m.name,
                            "line": m.lineno,
                            "args": [a.arg for a in m.args.args],
                        }
                        for m in node.body
                        if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef))
                    ]
                    symbols.append(
                        {
                            "kind": "class",
                            "name": node.name,
                            "line": node.lineno,
                            "end_line": getattr(node, "end_lineno", node.lineno),
                            "methods": methods,
                        }
                    )
            return _ok("code_outline", {"file": str(fpath), "symbols": symbols})

        # Generic regex fallback for Rust, JS/TS, Go, C/C++
        rx = re.compile(
            r"^\s*(?:pub\s+)?(?:async\s+)?(?:fn|def|function|class|struct|enum|impl|interface|type)\s+([A-Za-z_][A-Za-z0-9_]*)"
        )
        generic_symbols: List[Dict[str, Any]] = []
        for idx, line in enumerate(source.splitlines(), 1):
            m = rx.match(line)
            if m:
                generic_symbols.append(
                    {"name": m.group(1), "line": idx, "signature": line.strip()[:120]}
                )
        return _ok("code_outline", {"file": str(fpath), "symbols": generic_symbols})


@ToolRegistry.register("file_find")
class FileFindTool(BaseTool):
    """Find files matching a glob pattern while skipping build/vendor directories."""

    tool_id = "file_find"

    @property
    def spec(self) -> ToolSpec:
        return ToolSpec(
            name="file_find",
            description=(
                "Find files by filename glob pattern under a directory, skipping "
                ".git, node_modules, target, .venv, and __pycache__."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "pattern": {
                        "type": "string",
                        "description": "Filename glob pattern (e.g. '*.py', '*config*').",
                        "default": "*",
                    },
                    "path": {
                        "type": "string",
                        "description": "Root directory (default '.').",
                        "default": ".",
                    },
                    "limit": {
                        "type": "integer",
                        "description": "Max files to return (default 100).",
                        "default": 100,
                    },
                },
            },
            category="code",
        )

    def execute(self, **params: Any) -> ToolResult:
        pattern = str(params.get("pattern") or "*")
        root = Path(params.get("path") or ".").expanduser().resolve()
        limit = max(1, min(int(params.get("limit", 100)), 500))
        if not root.exists():
            return _err("file_find", f"Path does not exist: {root}")
        if is_sensitive_file(root):
            return _err("file_find", "Access denied: path is a sensitive file.")

        found: List[Dict[str, Any]] = []
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = sorted(d for d in dirnames if d not in _IGNORE_DIRS)
            for fname in sorted(filenames):
                if fnmatch.fnmatch(fname, pattern):
                    fpath = Path(dirpath) / fname
                    if is_sensitive_file(fpath):
                        continue
                    try:
                        size = fpath.stat().st_size
                    except OSError:
                        size = 0
                    found.append({"path": str(fpath), "size_bytes": size})
                    if len(found) >= limit:
                        return _ok("file_find", {"count": len(found), "files": found})
        return _ok("file_find", {"count": len(found), "files": found})


__all__ = ["CodeOutlineTool", "CodeSearchTool", "FileFindTool"]
