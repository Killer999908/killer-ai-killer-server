"""Multi-agent vote tool - consensus from 3 perspectives."""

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
        r = httpx.post(
            f"{OMNIROUTE}/v1/chat/completions",
            json={"model": CLOUD_MODEL, "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}], "max_tokens": 600, "reasoning_effort": "none"},
            timeout=60,
        )
        r.raise_for_status()
        return (r.json().get("choices") or [{}])[0].get("message", {}).get("content", "")
    except Exception:
        pass
    try:
        r = httpx.post(
            f"{LOCAL_URL}/api/chat",
            json={"model": LOCAL_MODEL, "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}], "stream": False},
            timeout=120,
        )
        r.raise_for_status()
        return (r.json().get("message") or {}).get("content", "")
    except Exception as exc:
        return "Model error: %s" % exc


PERSPECTIVES = [
    ("analyst", "You are an analyst. Provide a detailed, evidence-based answer. Be thorough."),
    ("critic", "You are a critic. Challenge assumptions, find flaws, and propose counter-arguments."),
    ("synthesizer", "You are a synthesizer. Produce a concise, balanced final answer combining insights."),
]


@ToolRegistry.register("multi_agent_vote")
class MultiAgentVoteTool(BaseTool):
    tool_id = "multi_agent_vote"

    @property
    def spec(self):
        from killer.tools._stubs import ToolSpec
        return ToolSpec(
            name="multi_agent_vote",
            description="Run 3 agent perspectives (analyst, critic, synthesizer) on a question and return consensus.",
            parameters={
                "type": "object",
                "properties": {
                    "question": {"type": "string", "description": "The question to answer."},
                },
                "required": ["question"],
            },
            category="reasoning",
        )

    def execute(self, **params):
        question = params.get("question", "")
        if not question:
            return ToolResult(tool_name="multi_agent_vote", success=False, content="No question provided")

        answers = {}
        for name, system in PERSPECTIVES:
            answers[name] = _model_call(system, question)

        # Synthesize consensus
        consensus_prompt = (
            "Question: %s\n\n"
            "Analyst said:\n%s\n\n"
            "Critic said:\n%s\n\n"
            "Synthesizer said:\n%s\n\n"
            "Produce a single consensus answer that weighs all three perspectives."
        ) % (question, answers["analyst"], answers["critic"], answers["synthesizer"])
        consensus = _model_call("You are a consensus builder. Merge perspectives into one answer.", consensus_prompt)

        out = {
            "question": question,
            "perspectives": answers,
            "consensus": consensus,
        }
        return ToolResult(tool_name="multi_agent_vote", success=True, content=json.dumps(out, indent=2))


__all__ = ["MultiAgentVoteTool"]
