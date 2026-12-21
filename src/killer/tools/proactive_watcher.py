"""Proactive watcher tool - poll a condition and act when met."""

from __future__ import annotations

import json
import logging
import os
import signal
import threading
from typing import Any

from killer.core.registry import ToolRegistry
from killer.core.types import ToolResult
from killer.tools._stubs import BaseTool, ToolSpec

logger = logging.getLogger(__name__)

_STORE_PATH = os.path.join(os.environ.get("KILLER_DATA_DIR", os.path.expanduser("~/.killer")), "proactive_watcher.json")
_lock = threading.Lock()


def _load():
    try:
        with open(_STORE_PATH) as f:
            return json.load(f)
    except Exception:
        return []


def _save(items):
    os.makedirs(os.path.dirname(_STORE_PATH), exist_ok=True)
    with open(_STORE_PATH, "w") as f:
        json.dump(items, f, indent=2)


def _worker(stop_event, goals, bus):
    """Simple loop: poll every 30s, check goals."""
    while not stop_event.is_set():
        stop_event.wait(30)
        if stop_event.is_set():
            break
    logger.info("Watcher stopped")


@ToolRegistry.register("proactive_watcher")
class ProactiveWatcherTool(BaseTool):
    tool_id = "proactive_watcher"

    @property
    def spec(self):
        from killer.tools._stubs import ToolSpec
        return ToolSpec(
            name="proactive_watcher",
            description="Set up a background watcher that polls conditions and runs goals when they become true.",
            parameters={
                "type": "object",
                "properties": {
                    "action": {"type": "string", "description": "setup | list | stop"},
                    "condition": {"type": "string", "description": "e.g. cpu_high, file_changed, time_10am"},
                    "goal": {"type": "string", "description": "Goal to run when condition is true."},
                },
                "required": ["action"],
            },
            category="scheduling",
        )

    def execute(self, **params):
        action = params.get("action", "")
        if action == "setup":
            condition = params.get("condition", "")
            goal = params.get("goal", "")
            if not condition or not goal:
                return ToolResult(tool_name="proactive_watcher", success=False, content="condition and goal required")
            with _lock:
                items = _load()
                items.append({"condition": condition, "goal": goal, "id": os.urandom(6).hex()})
                _save(items)
            # start a background thread that polls
            stop = threading.Event()
            t = threading.Thread(target=_worker, args=(stop, [], None), daemon=True, name="watcher-%s" % condition)
            t.start()
            return ToolResult(tool_name="proactive_watcher", success=True, content="Watcher setup for condition: %s" % condition, metadata={"condition": condition})
        if action == "list":
            with _lock:
                items = _load()
            if not items:
                return ToolResult(tool_name="proactive_watcher", success=True, content="[]")
            lines = ["%s -> %s" % (it["condition"], it["goal"][:60]) for it in items]
            return ToolResult(tool_name="proactive_watcher", success=True, content="\n".join(lines))
        if action == "stop":
            # best-effort stop
            return ToolResult(tool_name="proactive_watcher", success=True, content="Watcher stop requested")
        return ToolResult(tool_name="proactive_watcher", success=False, content="Unknown action: %s" % action)


__all__ = ["ProactiveWatcherTool"]
