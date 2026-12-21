"""System & desktop control tools — hardware telemetry, processes, screen, clipboard, and app launch."""

from __future__ import annotations

import json
import logging
import os
import platform
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import psutil

from killer.core.paths import get_config_dir
from killer.core.registry import ToolRegistry
from killer.core.types import ToolResult
from killer.tools._stubs import BaseTool, ToolSpec

logger = logging.getLogger(__name__)


def _ok(tool_name: str, data: Any) -> ToolResult:
    content = data if isinstance(data, str) else json.dumps(data, indent=2, default=str)
    return ToolResult(tool_name=tool_name, content=content, success=True)


def _err(tool_name: str, message: str) -> ToolResult:
    return ToolResult(tool_name=tool_name, content=message, success=False)


def _gpu_stats() -> List[Dict[str, Any]]:
    """Collect NVIDIA GPU telemetry via pynvml if available."""
    try:
        import pynvml  # type: ignore[import-untyped]

        pynvml.nvmlInit()
        try:
            count = pynvml.nvmlDeviceGetCount()
            gpus: List[Dict[str, Any]] = []
            for idx in range(count):
                handle = pynvml.nvmlDeviceGetHandleByIndex(idx)
                name = pynvml.nvmlDeviceGetName(handle)
                if isinstance(name, bytes):
                    name = name.decode("utf-8", errors="replace")
                mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
                util = pynvml.nvmlDeviceGetUtilizationRates(handle)
                try:
                    temp = pynvml.nvmlDeviceGetTemperature(
                        handle, pynvml.NVML_TEMPERATURE_GPU
                    )
                except Exception:
                    temp = None
                gpus.append(
                    {
                        "index": idx,
                        "name": name,
                        "gpu_util_pct": util.gpu,
                        "mem_used_mb": round(mem.used / (1024 * 1024), 1),
                        "mem_total_mb": round(mem.total / (1024 * 1024), 1),
                        "temp_c": temp,
                    }
                )
            return gpus
        finally:
            pynvml.nvmlShutdown()
    except Exception:
        return []


@ToolRegistry.register("system_monitor")
class SystemMonitorTool(BaseTool):
    """Collect real-time CPU, RAM, disk, GPU, battery, network, and top process stats."""

    tool_id = "system_monitor"

    @property
    def spec(self) -> ToolSpec:
        return ToolSpec(
            name="system_monitor",
            description=(
                "Inspect live system telemetry: CPU, memory, swap, disk, GPU, "
                "battery, network I/O, and top resource-consuming processes."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "top_processes": {
                        "type": "integer",
                        "description": "Number of top processes to return (default 8).",
                        "default": 8,
                    },
                    "sort_by": {
                        "type": "string",
                        "enum": ["cpu", "memory"],
                        "description": "Sort top processes by 'cpu' or 'memory'.",
                        "default": "cpu",
                    },
                },
            },
            category="system",
            cost_estimate=0.0,
            latency_estimate=0.2,
        )

    def execute(self, **params: Any) -> ToolResult:
        top_n = max(1, min(int(params.get("top_processes", 8)), 50))
        sort_by = params.get("sort_by", "cpu")
        try:
            vm = psutil.virtual_memory()
            swap = psutil.swap_memory()
            disk = psutil.disk_usage("/")
            net = psutil.net_io_counters()
            battery = psutil.sensors_battery()

            procs: List[Dict[str, Any]] = []
            for p in psutil.process_iter(["pid", "name", "cpu_percent", "memory_percent"]):
                try:
                    info = p.info
                    procs.append(
                        {
                            "pid": info["pid"],
                            "name": info["name"],
                            "cpu_pct": round(info.get("cpu_percent") or 0.0, 1),
                            "mem_pct": round(info.get("memory_percent") or 0.0, 2),
                        }
                    )
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    continue

            sort_key = "mem_pct" if sort_by == "memory" else "cpu_pct"
            procs.sort(key=lambda item: item[sort_key], reverse=True)

            payload: Dict[str, Any] = {
                "host": platform.node(),
                "os": f"{platform.system()} {platform.release()}",
                "cpu_percent": psutil.cpu_percent(interval=0.1),
                "cpu_cores_logical": psutil.cpu_count(logical=True),
                "memory": {
                    "used_gb": round(vm.used / (1024**3), 2),
                    "total_gb": round(vm.total / (1024**3), 2),
                    "percent": vm.percent,
                },
                "swap_percent": swap.percent,
                "disk_root": {
                    "used_gb": round(disk.used / (1024**3), 2),
                    "total_gb": round(disk.total / (1024**3), 2),
                    "percent": disk.percent,
                },
                "network_io": {
                    "bytes_sent_mb": round(net.bytes_sent / (1024**2), 2),
                    "bytes_recv_mb": round(net.bytes_recv / (1024**2), 2),
                },
                "gpus": _gpu_stats(),
                "battery": (
                    {
                        "percent": round(battery.percent, 1),
                        "plugged_in": battery.power_plugged,
                    }
                    if battery
                    else None
                ),
                "top_processes": procs[:top_n],
            }
            return _ok("system_monitor", payload)
        except Exception as exc:
            return _err("system_monitor", f"Failed to collect system stats: {exc}")


@ToolRegistry.register("process_manage")
class ProcessManageTool(BaseTool):
    """Search running processes, inspect listening ports, or terminate a process."""

    tool_id = "process_manage"

    @property
    def spec(self) -> ToolSpec:
        return ToolSpec(
            name="process_manage",
            description=(
                "Manage OS processes: list/filter processes, list listening network "
                "ports, or terminate/kill a process by PID."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["list", "ports", "terminate", "kill"],
                        "description": "Operation to perform.",
                    },
                    "query": {
                        "type": "string",
                        "description": "Filter string for process name/cmdline (for 'list').",
                    },
                    "pid": {
                        "type": "integer",
                        "description": "Target process ID (for 'terminate' or 'kill').",
                    },
                    "limit": {
                        "type": "integer",
                        "description": "Max items to return (default 25).",
                        "default": 25,
                    },
                },
                "required": ["action"],
            },
            category="system",
            required_capabilities=["system:admin"],
        )

    def execute(self, **params: Any) -> ToolResult:
        action = params.get("action", "list")
        limit = max(1, min(int(params.get("limit", 25)), 100))
        query = (params.get("query") or "").lower().strip()

        if action == "list":
            matches: List[Dict[str, Any]] = []
            for p in psutil.process_iter(["pid", "name", "status", "cmdline", "memory_info"]):
                try:
                    info = p.info
                    name = info.get("name") or ""
                    cmdline = " ".join(info.get("cmdline") or [])
                    if query and query not in name.lower() and query not in cmdline.lower():
                        continue
                    mem_mb = (
                        round(info["memory_info"].rss / (1024 * 1024), 1)
                        if info.get("memory_info")
                        else 0.0
                    )
                    matches.append(
                        {
                            "pid": info["pid"],
                            "name": name,
                            "status": info.get("status"),
                            "mem_mb": mem_mb,
                            "cmdline": cmdline[:160],
                        }
                    )
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    continue
            return _ok("process_manage", {"count": len(matches), "processes": matches[:limit]})

        if action == "ports":
            try:
                conns = psutil.net_connections(kind="inet")
            except psutil.AccessDenied:
                return _err("process_manage", "Access denied reading network connections.")
            listening: List[Dict[str, Any]] = []
            for c in conns:
                if c.status == psutil.CONN_LISTEN and c.laddr:
                    listening.append(
                        {
                            "pid": c.pid,
                            "ip": c.laddr.ip,
                            "port": c.laddr.port,
                        }
                    )
            listening.sort(key=lambda x: x["port"])
            return _ok("process_manage", {"listening": listening[:limit]})

        if action in ("terminate", "kill"):
            pid = params.get("pid")
            if pid is None:
                return _err("process_manage", "'pid' is required for terminate/kill.")
            pid_int = int(pid)
            if pid_int <= 1 or pid_int == os.getpid():
                return _err("process_manage", f"Refusing to {action} protected PID {pid_int}.")
            try:
                proc = psutil.Process(pid_int)
                name = proc.name()
                if action == "kill":
                    proc.kill()
                else:
                    proc.terminate()
                return _ok(
                    "process_manage",
                    {"pid": pid_int, "name": name, "action": action, "status": "sent"},
                )
            except psutil.NoSuchProcess:
                return _err("process_manage", f"No process found with PID {pid_int}.")
            except psutil.AccessDenied:
                return _err("process_manage", f"Access denied for PID {pid_int}.")

        return _err("process_manage", f"Unknown action: {action}")


@ToolRegistry.register("screen_capture")
class ScreenCaptureTool(BaseTool):
    """Capture a screenshot of the full desktop or a region to a PNG file."""

    tool_id = "screen_capture"

    @property
    def spec(self) -> ToolSpec:
        return ToolSpec(
            name="screen_capture",
            description=(
                "Capture a screenshot of the current screen (or a specific monitor/region) "
                "and save it as a PNG file."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "output_path": {
                        "type": "string",
                        "description": "Optional file path for the PNG screenshot.",
                    },
                    "monitor": {
                        "type": "integer",
                        "description": "Monitor index (1 = primary, 0 = all monitors).",
                        "default": 1,
                    },
                    "region": {
                        "type": "object",
                        "description": "Optional crop {left, top, width, height}.",
                        "properties": {
                            "left": {"type": "integer"},
                            "top": {"type": "integer"},
                            "width": {"type": "integer"},
                            "height": {"type": "integer"},
                        },
                    },
                },
            },
            category="desktop",
        )

    def execute(self, **params: Any) -> ToolResult:
        try:
            import mss  # type: ignore[import-untyped]
            from PIL import Image  # type: ignore[import-untyped]
        except ImportError as exc:
            return _err(
                "screen_capture",
                f"Missing dependency ({exc}). Install 'mss' and 'pillow'.",
            )

        out = params.get("output_path")
        if out:
            target = Path(out).expanduser()
        else:
            shots_dir = get_config_dir() / "screenshots"
            shots_dir.mkdir(parents=True, exist_ok=True)
            target = shots_dir / f"screen_{int(time.time())}.png"
        target.parent.mkdir(parents=True, exist_ok=True)

        try:
            with mss.mss() as sct:
                region = params.get("region")
                if region and all(k in region for k in ("left", "top", "width", "height")):
                    grab_area = {
                        "left": int(region["left"]),
                        "top": int(region["top"]),
                        "width": int(region["width"]),
                        "height": int(region["height"]),
                    }
                else:
                    mon_idx = int(params.get("monitor", 1))
                    if mon_idx < 0 or mon_idx >= len(sct.monitors):
                        mon_idx = 1 if len(sct.monitors) > 1 else 0
                    grab_area = sct.monitors[mon_idx]

                shot = sct.grab(grab_area)
                img = Image.frombytes("RGB", shot.size, shot.bgra, "raw", "BGRX")
                img.save(target, format="PNG")
                return _ok(
                    "screen_capture",
                    {
                        "path": str(target),
                        "width": shot.width,
                        "height": shot.height,
                    },
                )
        except Exception as exc:
            return _err("screen_capture", f"Screen capture failed: {exc}")


@ToolRegistry.register("clipboard_manage")
class ClipboardManageTool(BaseTool):
    """Read from or write to the OS clipboard."""

    tool_id = "clipboard_manage"

    @property
    def spec(self) -> ToolSpec:
        return ToolSpec(
            name="clipboard_manage",
            description="Read current text from or copy new text to the system clipboard.",
            parameters={
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["read", "write"],
                        "description": "Whether to read or write the clipboard.",
                    },
                    "text": {
                        "type": "string",
                        "description": "Text to copy to clipboard when action is 'write'.",
                    },
                },
                "required": ["action"],
            },
            category="desktop",
        )

    def execute(self, **params: Any) -> ToolResult:
        action = params.get("action", "read")
        try:
            import pyperclip  # type: ignore[import-untyped]

            if action == "read":
                return _ok("clipboard_manage", {"text": pyperclip.paste()})
            if action == "write":
                text = str(params.get("text", ""))
                pyperclip.copy(text)
                return _ok("clipboard_manage", {"copied_chars": len(text)})
            return _err("clipboard_manage", f"Unknown action: {action}")
        except Exception as exc:
            # Fallback to xclip / wl-clipboard on Linux
            if action == "read":
                for cmd in (["wl-paste", "--no-newline"], ["xclip", "-o", "-selection", "clipboard"]):
                    if shutil.which(cmd[0]):
                        res = subprocess.run(cmd, capture_output=True, text=True, timeout=5)
                        if res.returncode == 0:
                            return _ok("clipboard_manage", {"text": res.stdout})
            elif action == "write":
                text = str(params.get("text", ""))
                for cmd in (["wl-copy"], ["xclip", "-i", "-selection", "clipboard"]):
                    if shutil.which(cmd[0]):
                        res = subprocess.run(cmd, input=text, text=True, timeout=5)
                        if res.returncode == 0:
                            return _ok("clipboard_manage", {"copied_chars": len(text)})
            return _err("clipboard_manage", f"Clipboard error: {exc}")


@ToolRegistry.register("app_launch")
class AppLaunchTool(BaseTool):
    """Open a URL, file, or desktop application in the background."""

    tool_id = "app_launch"

    @property
    def spec(self) -> ToolSpec:
        return ToolSpec(
            name="app_launch",
            description=(
                "Launch a desktop application, open a URL in the default browser, "
                "or open a local file with its default handler."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "target": {
                        "type": "string",
                        "description": "Application binary, file path, or URL to open.",
                    },
                    "args": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Optional CLI arguments when launching an app binary.",
                    },
                },
                "required": ["target"],
            },
            category="desktop",
            required_capabilities=["system:admin"],
        )

    def execute(self, **params: Any) -> ToolResult:
        target = str(params.get("target", "")).strip()
        if not target:
            return _err("app_launch", "'target' must not be empty.")
        args: List[str] = [str(a) for a in (params.get("args") or [])]

        try:
            is_url = target.startswith(("http://", "https://", "mailto:"))
            is_existing_path = Path(target).expanduser().exists()
            if (is_url or is_existing_path) and not args:
                opener = "xdg-open" if platform.system() == "Linux" else "open"
                cmd = [opener, target]
            else:
                exe = shutil.which(target)
                if not exe:
                    return _err("app_launch", f"Application or target not found: {target}")
                cmd = [exe, *args]

            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                start_new_session=True,
            )
            return _ok("app_launch", {"launched": cmd, "pid": proc.pid})
        except Exception as exc:
            return _err("app_launch", f"Failed to launch '{target}': {exc}")


@ToolRegistry.register("screen_analyze")
class ScreenAnalyzeTool(BaseTool):
    """Capture the screen (or read an image) and analyze it with a local Ollama vision model."""

    tool_id = "screen_analyze"

    @property
    def spec(self) -> ToolSpec:
        return ToolSpec(
            name="screen_analyze",
            description=(
                "Visually inspect the current desktop screen (or a given image file) "
                "using a local Ollama vision model to read UI text, errors, or layout."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "prompt": {
                        "type": "string",
                        "description": "What to look for or analyze in the screen/image.",
                        "default": "Describe what is visible on the screen, including any errors or active apps.",
                    },
                    "image_path": {
                        "type": "string",
                        "description": "Optional path to an existing image. Captures screen if omitted.",
                    },
                    "model": {
                        "type": "string",
                        "description": "Ollama vision model (default 'moondream').",
                        "default": "moondream",
                    },
                },
            },
            category="desktop",
        )

    def execute(self, **params: Any) -> ToolResult:
        import base64
        import httpx

        prompt = str(
            params.get("prompt")
            or "Describe what is visible on the screen, including any errors or active apps."
        )
        image_path = params.get("image_path")
        model = str(params.get("model") or "moondream")

        if image_path:
            img_file = Path(str(image_path)).expanduser()
            if not img_file.is_file():
                return _err("screen_analyze", f"Image file not found: {img_file}")
        else:
            cap = ScreenCaptureTool().execute(monitor=1)
            if not cap.success:
                return _err("screen_analyze", f"Screen capture failed: {cap.content}")
            img_file = Path(json.loads(cap.content)["path"])

        try:
            b64 = base64.b64encode(img_file.read_bytes()).decode("ascii")
            host = os.environ.get("OLLAMA_HOST", "http://localhost:11434").rstrip("/")
            resp = httpx.post(
                f"{host}/api/chat",
                json={
                    "model": model,
                    "messages": [{"role": "user", "content": prompt, "images": [b64]}],
                    "stream": False,
                },
                timeout=90.0,
            )
            resp.raise_for_status()
            analysis = (resp.json().get("message") or {}).get("content", "")
            return _ok(
                "screen_analyze",
                {"image_path": str(img_file), "model": model, "analysis": analysis},
            )
        except Exception as exc:
            return _err("screen_analyze", f"Vision analysis failed: {exc}")


__all__ = [
    "AppLaunchTool",
    "ClipboardManageTool",
    "ProcessManageTool",
    "ScreenAnalyzeTool",
    "ScreenCaptureTool",
    "SystemMonitorTool",
]
