"""Screen vision tool - describe what is on screen using OCR + LLM interpretation."""

from __future__ import annotations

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


def _model_call(messages):
    # Screen content is private: process it with the local model only.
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


def _capture_screen_text():
    # Try to read screen via existing read_screen tool
    try:
        import killer.tools  # noqa
        from killer.core.registry import ToolRegistry
        if ToolRegistry.contains("read_screen"):
            res = ToolRegistry.create("read_screen").execute(question="Describe everything visible on screen.")
            if res.success:
                return res.content
    except Exception:
        pass
    # Try mss + pytesseract OCR
    try:
        import mss
        import pytesseract
        from PIL import Image
        with mss.mss() as sct:
            monitor = sct.monitors[1]
            img = sct.grab(monitor)
            pil = Image.frombytes("RGB", img.size, img.bgra, "raw", "BGRX")
            text = pytesseract.image_to_string(pil)
            return text.strip() or "No text detected on screen."
    except Exception as exc:
        logger.debug("Screen capture failed: %s", exc)
    return None


@ToolRegistry.register("screen_vision")
class ScreenVisionTool(BaseTool):
    tool_id = "screen_vision"

    @property
    def spec(self):
        from killer.tools._stubs import ToolSpec
        return ToolSpec(
            name="screen_vision",
            description="Describe what is on the user's screen using OCR + LLM interpretation. Optionally answer a question about it.",
            parameters={
                "type": "object",
                "properties": {
                    "question": {"type": "string", "description": "Optional question about the screen content."},
                },
            },
            category="perception",
        )

    def execute(self, **params):
        question = params.get("question", "What is on this screen? Describe it.")
        screen_text = _capture_screen_text()
        if not screen_text:
            return ToolResult(tool_name="screen_vision", success=False, content="Could not capture screen content.")
        prompt = (
            "Screen content (OCR/text):\n%s\n\n"
            "Question: %s\n"
            "Answer based only on the screen content above."
        ) % (screen_text[:4000], question)
        answer = _model_call([{"role": "user", "content": prompt}])
        return ToolResult(tool_name="screen_vision", success=True, content=answer)


__all__ = ["ScreenVisionTool"]
