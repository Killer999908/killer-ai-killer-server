"""Autonomous solve tool - plan, act, verify, retry loop."""

from __future__ import annotations

import json
import logging
import os
from typing import Any, Dict, List

import httpx

from killer.core.registry import ToolRegistry
from killer.core.types import ToolResult
from killer.tools._stubs import BaseTool, ToolSpec

logger = logging.getLogger(__name__)

OMNIROUTE = os.environ.get("OMNIROUTE_URL", "http://127.0.0.1:20128").rstrip("/")
LOCAL_URL = os.environ.get("OLLAMA_HOST", "http://localhost:11434").rstrip("/")
CLOUD_MODEL = os.environ.get("CLOUD_MODEL", "killer-free")
LOCAL_MODEL = os.environ.get("OMNIROUTE_LOCAL_FALLBACK", "deepseek-coder:latest")


def _model_call(messages, heavy=False):
    # Try cloud first, fall back to local Ollama
    try:
        r = httpx.post(
            f"{OMNIROUTE}/v1/chat/completions",
            json={"model": CLOUD_MODEL, "messages": messages, "max_tokens": 1200, "reasoning_effort": "none"},
            timeout=60,
        )
        r.raise_for_status()
        return (r.json().get("choices") or [{}])[0].get("message", {}).get("content", "")
    except Exception:
        pass
    # local
    try:
        r = httpx.post(
            f"{LOCAL_URL}/api/chat",
            json={"model": LOCAL_MODEL, "messages": messages, "stream": False},
            timeout=120,
        )
        r.raise_for_status()
        return (r.json().get("message") or {}).get("content", "")
    except Exception as exc:
        return "Model error: %s" % exc


# Read-only / low-risk tools a model-planned autonomous loop may call. Tools
# that run code, touch the shell, write files or change devices are excluded;
# use them directly through the normal user-approved path instead.
_SAFE_AUTONOMOUS_TOOLS = frozenset(
    {
        "think",
        "calculator",
        "web_search",
        "retrieval",
        "weather",
        "http_request",
        "file_read",
        "code_search",
        "code_outline",
        "file_find",
        "memory_manage",
        "knowledge_search",
        "knowledge_tools",
        "task_planner",
        "multi_agent_solve",
        "multi_agent_vote",
        "web_intel",
        "net_diag",
        "github_intel",
        "arxiv_search",
        "rss_fetch",
    }
)


def _run_tool(name, args):
    if name not in _SAFE_AUTONOMOUS_TOOLS:
        return "ERROR: tool '%s' is not allowed inside autonomous_solve" % name
    import killer.tools  # noqa
    from killer.core.registry import ToolRegistry
    try:
        res = ToolRegistry.create(name).execute(**args)
        return res.content if res.success else "ERROR: %s" % res.content
    except Exception as exc:
        return "ERROR: %s" % exc


@ToolRegistry.register("autonomous_solve")
class AutonomousSolveTool(BaseTool):
    tool_id = "autonomous_solve"

    @property
    def spec(self):
        from killer.tools._stubs import ToolSpec
        return ToolSpec(
            name="autonomous_solve",
            description="Plan, act, verify, retry loop to solve a complex goal autonomously. Returns final answer and trace.",
            parameters={
                "type": "object",
                "properties": {
                    "goal": {"type": "string", "description": "The goal to achieve."},
                    "max_steps": {"type": "integer", "description": "Max steps (default 8)."},
                    "max_retries": {"type": "integer", "description": "Max retries per step (default 2)."},
                },
                "required": ["goal"],
            },
            category="reasoning",
        )

    def execute(self, **params):
        goal = params.get("goal", "")
        if not goal:
            return ToolResult(tool_name="autonomous_solve", success=False, content="No goal provided")
        max_steps = int(params.get("max_steps", 8))
        max_retries = int(params.get("max_retries", 2))

        # Import available tools list
        import killer.tools  # noqa
        from killer.core.registry import ToolRegistry
        tool_names = [n for n in ToolRegistry.keys() if n in _SAFE_AUTONOMOUS_TOOLS]
        tools_desc = ", ".join(tool_names[:60])

        trace = []
        # Step 1: plan
        plan_prompt = (
            "You are Killer's autonomous planner. Goal: %s\n"
            "Available tools: %s\n"
            "Break the goal into a numbered list of concrete steps. "
            "Each step should be one tool call or one reasoning action. "
            "Output ONLY a JSON array of steps, each: {\"step\": N, \"action\": \"...\", \"tool\": \"tool_name or null\", \"args\": {}}."
        ) % (goal, tools_desc)
        plan_text = _model_call([{"role": "user", "content": plan_prompt}])
        # parse plan
        steps = []
        try:
            import re
            m = re.search(r"\[.*\]", plan_text, re.S)
            if m:
                steps = json.loads(m.group(0))
        except Exception:
            steps = [{"step": 1, "action": goal, "tool": None, "args": {}}]

        if not steps:
            steps = [{"step": 1, "action": goal, "tool": None, "args": {}}]

        context = "Goal: %s\n" % goal
        for step in steps[:max_steps]:
            action = step.get("action", "")
            tool = step.get("tool")
            args = step.get("args", {}) or {}
            step_num = step.get("step", "?")
            trace.append("Step %s: %s" % (step_num, action))

            # Execute tool if specified
            result = ""
            if tool and tool in tool_names:
                for attempt in range(max_retries + 1):
                    result = _run_tool(tool, args)
                    if not result.startswith("ERROR"):
                        break
                    # retry with same args
                trace.append("  -> %s" % result[:500])
            else:
                # reasoning step: ask model
                reasoning_prompt = (
                    "%s\n\nContext so far:\n%s\n\nStep: %s\n"
                    "Provide the result of this reasoning step concisely."
                ) % (goal, context, action)
                result = _model_call([{"role": "user", "content": reasoning_prompt}])
                trace.append("  -> %s" % result[:500])

            context += "\nStep %s result: %s\n" % (step_num, result[:1000])

        # Final synthesis
        synth_prompt = (
            "Goal: %s\n\nExecution trace:\n%s\n\n"
            "Provide a clear final answer to the goal based on the trace."
        ) % (goal, "\n".join(trace))
        final = _model_call([{"role": "user", "content": synth_prompt}])

        out = {
            "goal": goal,
            "steps": len(steps),
            "final_answer": final,
            "trace": trace,
        }
        return ToolResult(tool_name="autonomous_solve", success=True, content=json.dumps(out, indent=2))


__all__ = ["AutonomousSolveTool"]
