"""Wake word voice tool - real microphone wake-word detection using Vosk."""

from __future__ import annotations

import json
import logging
import os
import threading
from typing import Any

from killer.core.registry import ToolRegistry
from killer.core.types import ToolResult
from killer.tools._stubs import BaseTool, ToolSpec

logger = logging.getLogger(__name__)

def _default_model_path():
    env = os.environ.get("VOSK_MODEL_PATH", "")
    if env:
        return os.path.expanduser(env)
    for candidate in ("~/.openclaw/vosk-model", "~/.killer/models/vosk", "~/vosk-model-small"):
        path = os.path.expanduser(candidate)
        if os.path.isdir(path):
            return path
    return os.path.expanduser("~/vosk-model-small")


_VOSK_MODEL_PATH = _default_model_path()
_wake_state = {"listening": False, "activated": False, "last_phrase": ""}
_wake_lock = threading.Lock()
_listener_thread = None
_stop_event = None


def _vosk_available():
    try:
        import vosk
        return True
    except ImportError:
        return False


def _listener_loop(stop_event, model_path, wake_word):
    global _wake_state
    try:
        import vosk
        import sounddevice as sd
    except ImportError as exc:
        logger.error("Missing dependency: %s", exc)
        return

    if not os.path.isdir(model_path):
        logger.error("Vosk model not found at %s", model_path)
        with _wake_lock:
            _wake_state["listening"] = False
        return

    try:
        model = vosk.Model(model_path)
        recognizer = vosk.KaldiRecognizer(model, 16000)
    except Exception as exc:
        logger.error("Failed to load Vosk model at %s: %s", model_path, exc)
        with _wake_lock:
            _wake_state["listening"] = False
        return

    def callback(indata, frames, time_info, status):
        if stop_event.is_set():
            return
        if recognizer.AcceptWaveform(indata.tobytes()):
            res = json.loads(recognizer.Result())
            text = res.get("text", "").lower()
            with _wake_lock:
                _wake_state["last_phrase"] = text
                if wake_word in text:
                    _wake_state["activated"] = True
                    logger.info("Wake word detected: %s", text)

    try:
        with sd.InputStream(samplerate=16000, blocksize=8000, dtype="int16", channels=1, callback=callback):
            while not stop_event.is_set():
                sd.sleep(100)
    except Exception as exc:
        logger.error("Wake word listener error: %s", exc)
    finally:
        with _wake_lock:
            _wake_state["listening"] = False


@ToolRegistry.register("wake_word_voice")
class WakeWordVoiceTool(BaseTool):
    tool_id = "wake_word_voice"

    @property
    def spec(self):
        from killer.tools._stubs import ToolSpec
        return ToolSpec(
            name="wake_word_voice",
            description="Listen for wake word 'hey killer' and activate voice session. Uses Vosk offline STT.",
            parameters={
                "type": "object",
                "properties": {
                    "action": {"type": "string", "description": "start | stop | status"},
                    "wake_word": {"type": "string", "description": "Custom wake word (default: 'hey killer')."},
                },
                "required": ["action"],
            },
            category="voice",
        )

    def execute(self, **params):
        global _listener_thread, _stop_event
        action = params.get("action", "")
        wake_word = params.get("wake_word", "hey killer").lower()

        if not _vosk_available():
            return ToolResult(tool_name="wake_word_voice", success=False, content="Vosk not installed. Run: pip install vosk")

        if action == "status":
            with _wake_lock:
                return ToolResult(tool_name="wake_word_voice", success=True, content="listening=%s activated=%s last_phrase=%s" % (_wake_state["listening"], _wake_state["activated"], _wake_state["last_phrase"]))

        if action == "start":
            model_path = _default_model_path()
            if not os.path.isdir(model_path):
                return ToolResult(tool_name="wake_word_voice", success=False, content="Vosk model not found. Set VOSK_MODEL_PATH to your model folder.")
            with _wake_lock:
                if _wake_state["listening"]:
                    return ToolResult(tool_name="wake_word_voice", success=True, content="Already listening")
                _wake_state["listening"] = True
                _wake_state["activated"] = False
                _wake_state["last_phrase"] = ""
            _stop_event = threading.Event()
            _listener_thread = threading.Thread(target=_listener_loop, args=(_stop_event, model_path, wake_word), daemon=True, name="vosk-wake-listener")
            _listener_thread.start()
            return ToolResult(tool_name="wake_word_voice", success=True, content="Wake word listener started (Vosk). Say '%s' to activate." % wake_word)

        if action == "stop":
            with _wake_lock:
                _wake_state["listening"] = False
                _wake_state["activated"] = False
            if _stop_event is not None:
                _stop_event.set()
            if _listener_thread is not None:
                _listener_thread.join(timeout=2)
            return ToolResult(tool_name="wake_word_voice", success=True, content="Wake word listener stopped")

        return ToolResult(tool_name="wake_word_voice", success=False, content="Unknown action: %s" % action)


__all__ = ["WakeWordVoiceTool"]
