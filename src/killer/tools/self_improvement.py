"""Self-improvement tool - analyze recent traces and suggest prompt/config updates."""

from __future__ import annotations

import json
import logging
import os
from typing import Any

from killer.core.registry import ToolRegistry
from killer.core.types import ToolResult
from killer.tools._stubs import BaseTool, ToolSpec
from killer.traces.store import TraceStore

logger = logging.getLogger(__name__)

@ToolRegistry.register("self_improvement")
class SelfImprovementTool(BaseTool):
    tool_id = "self_improvement"

    @property
    def spec(self):
        from killer.tools._stubs import ToolSpec
        return ToolSpec(
            name="self_improvement",
            description="Analyze recent traces and conversation history to suggest prompt improvements or config changes.",
            parameters={
                "type": "object",
                "properties": {
                    "analysis_type": {"type": "string", "description": "prompt_tuning | config_optimization | capability_gap", "default": "prompt_tuning"},
                    "focus_area": {"type": "string", "description": "Optional area to focus on."},
                    "limit": {"type": "integer", "description": "Max traces to analyze (default 20)."},
                },
                "required": ["analysis_type"],
            },
            category="meta",
        )

    def execute(self, **params):
        analysis_type = params.get("analysis_type", "prompt_tuning")
        focus = params.get("focus_area", "")
        limit = int(params.get("limit", 20))

        # Read recent traces from the trace store
        db_path = os.environ.get("KILLER_TRACES_DB", os.path.expanduser("~/.killer/traces.db"))
        try:
            store = TraceStore(db_path)
            traces = store.list_traces(limit=limit)
            store.close()

            if not traces:
                return ToolResult(tool_name="self_improvement", success=True, content=json.dumps({
                    "analysis_type": analysis_type,
                    "focus_area": focus,
                    "summary": "No traces found in the trace store. Run some agent interactions first.",
                    "suggestions": [
                        "Execute tasks that use tool calls to generate traces",
                        "Check that KILLER_TRACES_DB points to the correct database",
                    ],
                }, indent=2))

            # Simple heuristic analysis
            tool_usage = {}
            outcome_counts = {}
            for t in traces:
                # Extract tool names from messages/steps
                msg = t.messages if t.messages else "[]"
                try:
                    msgs = json.loads(msg) if isinstance(msg, str) else msg
                except Exception:
                    msgs = []
                for m in msgs:
                    name = m.get("name", "unknown") if isinstance(m, dict) else str(m)[:30]
                    tool_usage[name] = tool_usage.get(name, 0) + 1

                out = t.outcome or "unknown"
                outcome_counts[out] = outcome_counts.get(out, 0) + 1

            # Generate suggestions based on patterns
            suggestions = []
            if tool_usage:
                top_tool = max(tool_usage, key=tool_usage.get)
                suggestions.append("Top used tool: %s (%d calls) - ensure adequate temperature/model settings" % (top_tool, tool_usage[top_tool]))
            if outcome_counts:
                success_rate = outcome_counts.get("success", 0) / max(1, sum(outcome_counts.values()))
                if success_rate < 0.7:
                    suggestions.append("Low success rate (%.1f%%) - consider adjusting prompts or tool selection" % (success_rate * 100))
                else:
                    suggestions.append("Good success rate (%.1f%%) - current configuration is effective" % (success_rate * 100))

            suggestions.extend([
                "Add frequently-used tools to system prompt for faster discovery",
                "Adjust temperature: lower (0.2-0.5) for factual, higher (0.7-0.9) for creative",
                "Register missing tools that would help the most common traced tasks",
            ])

            result = {
                "analysis_type": analysis_type,
                "focus_area": focus,
                "traces_analyzed": len(traces),
                "top_tools": dict(sorted(tool_usage.items(), key=lambda x: -x[1])[:5]) if tool_usage else {},
                "outcome_distribution": outcome_counts,
                "summary": "Trace-based analysis of recent agent runs.",
                "suggestions": suggestions,
            }
            return ToolResult(tool_name="self_improvement", success=True, content=json.dumps(result, indent=2))

        except Exception as exc:
            logger.error("Self-improvement analysis error: %s", exc, exc_info=True)
            return ToolResult(tool_name="self_improvement", success=False, content="Self-improvement analysis failed: %s" % exc)


__all__ = ["SelfImprovementTool"]
