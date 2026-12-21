"""Image understanding tool - describe images or answer questions using VLM."""

from __future__ import annotations

import base64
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


def _model_call(system, user, images=None):
    # Images and screen content stay local unless the user explicitly opts in.
    if os.environ.get("KILLER_ALLOW_CLOUD_IMAGES", "") == "1":
        try:
            content_parts = []
            if images:
                for img in images:
                    b64 = base64.b64encode(img).decode() if isinstance(img, bytes) else base64.b64encode(img).decode()
                    content_parts.append({"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": b64}})
            um = content_parts if content_parts else [{"type": "text", "text": user}]
            payload = {"model": CLOUD_MODEL, "messages": [{"role": "system", "content": system}, {"role": "user", "content": um}], "max_tokens": 800, "reasoning_effort": "none"}
            r = httpx.post(OMNIROUTE + "/v1/chat/completions", json=payload, timeout=60)
            r.raise_for_status()
            return (r.json().get("choices") or [{}])[0].get("message", {}).get("content", "")
        except Exception:
            pass
    try:
        r = httpx.post(LOCAL_URL + "/api/chat", json={"model": LOCAL_MODEL, "messages": [{"role": "system", "content": system}, {"role": "user", "content": [{"type": "text", "text": user}]}], "stream": False}, timeout=120)
        r.raise_for_status()
        return (r.json().get("message") or {}).get("content", "")
    except Exception as exc:
        return "Model error: %s" % exc


@ToolRegistry.register("image_understand")
class ImageUnderstandTool(BaseTool):
    tool_id = "image_understand"

    @property
    def spec(self):
        from killer.tools._stubs import ToolSpec
        return ToolSpec(
            name="image_understand",
            description="Describe an image or answer a question about it. Provide image data or a file path.",
            parameters={
                "type": "object",
                "properties": {
                    "image_data": {"type": "string", "description": "Base64-encoded JPEG/PNG image data."},
                    "question": {"type": "string", "description": "Question about the image"},
                },
                "required": ["question"],
            },
            category="perception",
        )

    def execute(self, **params):
        question = params.get("question", "")
        img_data = params.get("image_data", "")
        if not question:
            return ToolResult(tool_name="image_understand", success=False, content="No question provided")
        if not img_data:
            return ToolResult(tool_name="image_understand", success=False, content="No image data provided")
        answer = _model_call("You are an image description assistant. Answer the user's question about the image.", question, images=[base64.b64decode(img_data)])
        return ToolResult(tool_name="image_understand", success=True, content=answer)


__all__ = ["ImageUnderstandTool"]
