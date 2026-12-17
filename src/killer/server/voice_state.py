"""Voice state controller: manages two-way voice with interruption handling.

Tracks voice state (idle, listening, thinking, speaking) and supports
interruption when the user speaks while the assistant is speaking.
Everything stays on this machine.
"""

from __future__ import annotations

import threading
import time
from typing import Any, Callable

# Voice states
IDLE = "idle"
LISTENING = "listening"
THINKING = "thinking"
SPEAKING = "speaking"

_state = IDLE
_state_lock = threading.Lock()
_listeners: list[Callable[[str, str], None]] = []
_interrupted = False
_interrupt_lock = threading.Lock()


def get_state() -> str:
    """Return current voice state."""
    with _state_lock:
        return _state


def set_state(new_state: str) -> None:
    """Set voice state and notify listeners."""
    global _state
    with _state_lock:
        old = _state
        _state = new_state
    if old != new_state:
        for cb in _listeners:
            try:
                cb(old, new_state)
            except Exception:
                pass


def is_speaking() -> bool:
    return get_state() == SPEAKING


def is_listening() -> bool:
    return get_state() == LISTENING


def request_interrupt() -> bool:
    """Request interruption of current speech. Returns True if interrupted."""
    global _interrupted
    with _interrupt_lock:
        if get_state() == SPEAKING:
            _interrupted = True
            return True
        return False


def check_interrupted() -> bool:
    """Check if an interruption was requested."""
    with _interrupt_lock:
        return _interrupted


def clear_interrupt() -> None:
    """Clear the interruption flag."""
    global _interrupted
    with _interrupt_lock:
        _interrupted = False


def add_listener(cb: Callable[[str, str], None]) -> None:
    """Add a state change listener."""
    _listeners.append(cb)


def remove_listener(cb: Callable[[str, str], None]) -> None:
    """Remove a state change listener."""
    try:
        _listeners.remove(cb)
    except ValueError:
        pass


def turn_start() -> None:
    """Mark the start of a user turn."""
    clear_interrupt()
    set_state(LISTENING)


def turn_thinking() -> None:
    """Mark that the assistant is thinking."""
    set_state(THINKING)


def turn_speaking() -> None:
    """Mark that the assistant is speaking."""
    set_state(SPEAKING)


def turn_done() -> None:
    """Mark the end of a turn."""
    set_state(IDLE)


def interruptible_speak(text: str, speak_fn: Callable[[str], None]) -> bool:
    """Speak text with interruption support.

    Returns True if completed, False if interrupted.
    speak_fn is called with chunks of text.
    """
    global _interrupted
    clear_interrupt()
    turn_speaking()
    try:
        # Split into sentences for chunked speaking
        import re

        sentences = re.split(r"(?<=[.!?])\s+", text)
        for sentence in sentences:
            if check_interrupted():
                return False
            if sentence.strip():
                speak_fn(sentence.strip())
        return not check_interrupted()
    finally:
        turn_done()


def voice_status() -> dict[str, Any]:
    """Return voice status summary."""
    return {
        "state": get_state(),
        "interrupted": check_interrupted(),
        "listeners": len(_listeners),
    }


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description="Voice state controller")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("status", help="Show voice status")
    sub.add_parser("idle", help="Set state to idle")
    sub.add_parser("listening", help="Set state to listening")
    sub.add_parser("thinking", help="Set state to thinking")
    sub.add_parser("speaking", help="Set state to speaking")
    args = p.parse_args()
    if args.cmd == "status":
        print(voice_status())
    elif args.cmd == "idle":
        set_state(IDLE)
        print("ok")
    elif args.cmd == "listening":
        set_state(LISTENING)
        print("ok")
    elif args.cmd == "thinking":
        set_state(THINKING)
        print("ok")
    elif args.cmd == "speaking":
        set_state(SPEAKING)
        print("ok")
