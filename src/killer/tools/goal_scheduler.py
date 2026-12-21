"""Goal scheduler tool - schedule autonomous goals to run in background."""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from typing import Any, Dict, List

from killer.core.registry import ToolRegistry
from killer.core.types import ToolResult
from killer.tools._stubs import BaseTool, ToolSpec

logger = logging.getLogger(__name__)

_STORE_PATH = os.path.join(os.environ.get("KILLER_DATA_DIR", os.path.expanduser("~/.killer")), "goal_scheduler.json")
_lock = threading.Lock()


def _load() -> List[Dict[str, Any]]:
    try:
        with open(_STORE_PATH) as f:
            return json.load(f)
    except Exception:
        return []


def _save(items):
    os.makedirs(os.path.dirname(_STORE_PATH), exist_ok=True)
    with open(_STORE_PATH, "w") as f:
        json.dump(items, f, indent=2)


def _run_goal(goal_id, goal):
    # delay: run autonomous_solve after scheduled time
    try:
        import killer.tools  # noqa
        from killer.core.registry import ToolRegistry
        if ToolRegistry.contains("autonomous_solve"):
            res = ToolRegistry.create("autonomous_solve").execute(goal=goal)
            result = res.content if res.success else "ERROR: %s" % res.content
        else:
            result = "autonomous_solve not available"
    except Exception as exc:
        result = "ERROR: %s" % exc
    # store result
    with _lock:
        items = _load()
        for it in items:
            if it.get("id") == goal_id:
                it["status"] = "done"
                it["result"] = result[:4000]
                it["completed_at"] = time.time()
        _save(items)
    logger.info("Goal %s completed", goal_id)


@ToolRegistry.register("goal_scheduler")
class GoalSchedulerTool(BaseTool):
    tool_id = "goal_scheduler"

    @property
    def spec(self):
        from killer.tools._stubs import ToolSpec
        return ToolSpec(
            name="goal_scheduler",
            description="Schedule a goal to run autonomously in background after a delay, or list/cancel scheduled goals.",
            parameters={
                "type": "object",
                "properties": {
                    "action": {"type": "string", "description": "schedule | list | cancel | result"},
                    "goal": {"type": "string", "description": "Goal text (for schedule)."},
                    "delay_minutes": {"type": "number", "description": "Delay before running (default 0)."},
                    "goal_id": {"type": "string", "description": "Goal id (for cancel/result)."},
                },
                "required": ["action"],
            },
            category="scheduling",
        )

    def execute(self, **params):
        action = params.get("action", "")
        if action == "schedule":
            goal = params.get("goal", "")
            if not goal:
                return ToolResult(tool_name="goal_scheduler", success=False, content="No goal provided")
            delay = float(params.get("delay_minutes", 0))
            goal_id = os.urandom(8).hex()
            item = {
                "id": goal_id,
                "goal": goal,
                "delay_minutes": delay,
                "status": "scheduled",
                "created_at": time.time(),
                "run_at": time.time() + delay * 60,
            }
            with _lock:
                items = _load()
                items.append(item)
                _save(items)
            # start background thread
            def _worker():
                time.sleep(delay * 60)
                _run_goal(goal_id, goal)
            t = threading.Thread(target=_worker, daemon=True, name="goal-%s" % goal_id)
            t.start()
            return ToolResult(tool_name="goal_scheduler", success=True, content="Scheduled goal %s (runs in %.1f min)" % (goal_id, delay), metadata={"goal_id": goal_id})

        if action == "list":
            with _lock:
                items = _load()
            if not items:
                return ToolResult(tool_name="goal_scheduler", success=True, content="[]")
            lines = []
            for it in items:
                lines.append("%s [%s] %s (delay %sm)" % (it["id"], it["status"], it["goal"][:60], it.get("delay_minutes", 0)))
            return ToolResult(tool_name="goal_scheduler", success=True, content="\n".join(lines))

        if action == "cancel":
            goal_id = params.get("goal_id", "")
            if not goal_id:
                return ToolResult(tool_name="goal_scheduler", success=False, content="No goal_id provided")
            with _lock:
                items = _load()
                for it in items:
                    if it.get("id") == goal_id:
                        it["status"] = "cancelled"
                _save(items)
            return ToolResult(tool_name="goal_scheduler", success=True, content="Cancelled %s" % goal_id)

        if action == "result":
            goal_id = params.get("goal_id", "")
            if not goal_id:
                return ToolResult(tool_name="goal_scheduler", success=False, content="No goal_id provided")
            with _lock:
                items = _load()
            for it in items:
                if it.get("id") == goal_id:
                    return ToolResult(tool_name="goal_scheduler", success=True, content=it.get("result", "Not completed yet."), metadata={"status": it.get("status")})
            return ToolResult(tool_name="goal_scheduler", success=False, content="Goal %s not found" % goal_id)

        return ToolResult(tool_name="goal_scheduler", success=False, content="Unknown action: %s" % action)


__all__ = ["GoalSchedulerTool"]
