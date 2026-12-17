"""Parallel multi-model orchestration tool using specialized local Ollama models."""

from __future__ import annotations

import concurrent.futures
import json
import os
from typing import Any, Dict, List, Tuple

import httpx

from killer.core.registry import ToolRegistry
from killer.core.types import ToolResult
from killer.tools._stubs import BaseTool, ToolSpec

_DEFAULT_SPECIALISTS: List[Tuple[str, str, str]] = [
    (
        "analyst",
        "sorc/qwen3.5-instruct-uncensored:2b",
        "Provide a concise, structured breakdown of key facts, constraints, and steps.",
    ),
    (
        "engineer",
        "huihui_ai/qwen2.5-coder-abliterate:3b",
        "Provide the concrete technical, algorithmic, or implementation approach.",
    ),
    (
        "critic",
        "richardyoung/fable-qwen2.5-3b-abliterated:latest",
        "Identify edge cases, risks, and creative alternatives.",
    ),
]
_DEFAULT_SYNTHESIZER = "tripolskypetr/qwen3.5-uncensored-aggressive:4b"


def _query_ollama(host: str, model: str, system: str, prompt: str, timeout: float = 90.0) -> str:
    resp = httpx.post(
        f"{host}/api/chat",
        json={
            "model": model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": prompt},
            ],
            "stream": False,
        },
        timeout=timeout,
    )
    resp.raise_for_status()
    return (resp.json().get("message") or {}).get("content", "").strip()


@ToolRegistry.register("multi_agent_solve")
class MultiAgentSolveTool(BaseTool):
    """Run parallel specialized local models and synthesize their outputs."""

    tool_id = "multi_agent_solve"

    @property
    def spec(self) -> ToolSpec:
        return ToolSpec(
            name="multi_agent_solve",
            description=(
                "Solve a complex problem by running multiple specialized local Ollama "
                "models in parallel (analyst, engineer, critic) and synthesizing a "
                "unified answer with the 4B reasoning model."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "prompt": {
                        "type": "string",
                        "description": "Complex problem or question to solve.",
                    },
                    "synthesizer_model": {
                        "type": "string",
                        "description": "Optional synthesizer model override.",
                        "default": _DEFAULT_SYNTHESIZER,
                    },
                },
                "required": ["prompt"],
            },
            category="reasoning",
        )

    def execute(self, **params: Any) -> ToolResult:
        prompt = str(params.get("prompt", "")).strip()
        if not prompt:
            return ToolResult(
                tool_name="multi_agent_solve",
                content="'prompt' must not be empty.",
                success=False,
            )

        host = os.environ.get("OLLAMA_HOST", "http://localhost:11434").rstrip("/")
        synth_model = str(params.get("synthesizer_model") or _DEFAULT_SYNTHESIZER)

        specialist_outputs: Dict[str, str] = {}
        try:
            with concurrent.futures.ThreadPoolExecutor(max_workers=len(_DEFAULT_SPECIALISTS)) as pool:
                futures = {
                    pool.submit(_query_ollama, host, model, sys_msg, prompt): (role, model)
                    for role, model, sys_msg in _DEFAULT_SPECIALISTS
                }
                for fut in concurrent.futures.as_completed(futures):
                    role, model = futures[fut]
                    try:
                        specialist_outputs[f"{role} ({model})"] = fut.result()
                    except Exception as exc:
                        specialist_outputs[f"{role} ({model})"] = f"[error: {exc}]"

            combined = "\n\n".join(
                f"### {k}\n{v}" for k, v in specialist_outputs.items()
            )
            synth_prompt = (
                f"Original request:\n{prompt}\n\n"
                f"Specialist inputs:\n{combined}\n\n"
                "Synthesize the strongest, unified, actionable final answer."
            )
            final_answer = _query_ollama(
                host,
                synth_model,
                "You are Killer's master synthesizer. Merge specialist analyses into one crisp, accurate answer.",
                synth_prompt,
            )
            return ToolResult(
                tool_name="multi_agent_solve",
                content=json.dumps(
                    {
                        "synthesizer": synth_model,
                        "specialists": list(specialist_outputs.keys()),
                        "answer": final_answer,
                    },
                    indent=2,
                ),
                success=True,
            )
        except Exception as exc:
            return ToolResult(
                tool_name="multi_agent_solve",
                content=f"Multi-agent orchestration failed: {exc}",
                success=False,
            )


__all__ = ["MultiAgentSolveTool"]
