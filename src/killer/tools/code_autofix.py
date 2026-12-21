"""Code auto-fix tool - write code, run it, fix errors, repeat until passing."""

from __future__ import annotations

import json
import logging
import os
from typing import Any

import httpx

from killer.core.registry import ToolRegistry
from killer.core.types import ToolResult
from killer.tools._stubs import BaseTool, ToolSpec

logger = logging.getLogger(__name__)

OMNIROUTE = os.environ.get("OMNIROUTE_URL", "http://127.0.0.1:20128").rstrip("/")
LOCAL_URL = os.environ.get("OLLAMA_HOST", "http://localhost:11434").rstrip("/")
CLOUD_MODEL = os.environ.get("CLOUD_MODEL", "killer-free")
LOCAL_MODEL = os.environ.get("OMNIROUTE_LOCAL_FALLBACK", "deepseek-coder:latest")


def _model_call(system, user):
    try:
        r = httpx.post(OMNIROUTE + "/v1/chat/completions", json={"model": CLOUD_MODEL, "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}], "max_tokens": 1200, "reasoning_effort": "none"}, timeout=60)
        r.raise_for_status()
        return (r.json().get("choices") or [{}])[0].get("message", {}).get("content", "")
    except Exception:
        pass
    try:
        r = httpx.post(LOCAL_URL + "/api/chat", json={"model": LOCAL_MODEL, "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}], "stream": False}, timeout=120)
        r.raise_for_status()
        return (r.json().get("message") or {}).get("content", "")
    except Exception as exc:
        return "Model error: %s" % exc


def _run_code(code, lang="python"):
    try:
        import killer.tools  # noqa
        from killer.core.registry import ToolRegistry
        if lang == "python":
            if ToolRegistry.contains("code_interpreter"):
                res = ToolRegistry.create("code_interpreter").execute(code=code)
                return res.content if res.success else "ERROR: %s" % res.content
            if ToolRegistry.contains("repl"):
                res = ToolRegistry.create("repl").execute(code=code)
                return res.content if res.success else "ERROR: %s" % res.content
        return "No code execution tool available"
    except Exception as exc:
        return "ERROR: %s" % exc


@ToolRegistry.register("code_autofix")
class CodeAutofixTool(BaseTool):
    tool_id = "code_autofix"

    @property
    def spec(self):
        from killer.tools._stubs import ToolSpec
        return ToolSpec(
            name="code_autofix",
            description="Write code for a task, run it, fix errors automatically, repeat until it passes. Returns final working code.",
            parameters={
                "type": "object",
                "properties": {
                    "task": {"type": "string", "description": "What the code should do."},
                    "max_iterations": {"type": "integer", "description": "Max fix iterations (default 3)."},
                },
                "required": ["task"],
            },
            category="coding",
        )

    def execute(self, **params):
        task = params.get("task", "")
        if not task:
            return ToolResult(tool_name="code_autofix", success=False, content="No task provided")
        try:
            max_iter = max(0, int(params.get("max_iterations", 3)))
        except (TypeError, ValueError):
            max_iter = 3

        code = ""
        error = ""
        trace = []
        for i in range(max_iter + 1):
            if i == 0:
                gen_prompt = "Write Python code for this task: %s\nReturn ONLY the code, no explanation." % task
                code = _model_call("You are a Python code generator. Output only code.", gen_prompt)
            else:
                fix_prompt = "Task: %s\n\nPrevious code:\n%s\n\nError:\n%s\n\nFix the code. Return ONLY the corrected code, no explanation." % (task, code, error)
                code = _model_call("You are a Python code fixer. Output only corrected code.", fix_prompt)

            # strip markdown fences
            code = code.strip()
            if code.startswith("```"):
                lines = code.split("\n")
                code = "\n".join(lines[1:-1] if lines[-1].strip() == "```" else lines[1:])

            result = _run_code(code)
            trace.append("Iteration %d: %s" % (i + 1, result[:200]))
            if not result.startswith("ERROR"):
                out = {"task": task, "iterations": i + 1, "code": code, "result": result, "trace": trace}
                return ToolResult(tool_name="code_autofix", success=True, content=json.dumps(out, indent=2))
            error = result

        out = {"task": task, "iterations": max_iter + 1, "code": code, "last_error": error, "trace": trace}
        return ToolResult(tool_name="code_autofix", success=False, content=json.dumps(out, indent=2))


__all__ = ["CodeAutofixTool"]
