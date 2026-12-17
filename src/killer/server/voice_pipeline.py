"""Voice pipeline: audio capture and playback with interruption support.

Provides a simple interface for capturing speech (via STT) and playing
TTS audio, with interruption handling tied to voice_state.

On Linux this uses sounddevice if available; on Windows it uses winsound.
Everything stays on this machine.
"""

from __future__ import annotations

import logging
import threading
import time
from typing import Any, Callable

logger = logging.getLogger(__name__)

try:
    import sounddevice as sd
    _HAS_SD = True
except ImportError:
    _HAS_SD = False

try:
    import numpy as np
    _HAS_NP = True
except ImportError:
    _HAS_NP = False


def is_available() -> bool:
    """Check if audio pipeline is available on this system."""
    return _HAS_SD and _HAS_NP


def capture_speech(duration: float = 5.0, sample_rate: int = 16000) -> bytes | None:
    """Capture audio from microphone for a given duration.

    Returns raw audio bytes, or None if capture failed.
    """
    if not is_available():
        logger.warning("Audio capture not available (sounddevice/numpy missing)")
        return None
    try:
        import sounddevice as sd
        import numpy as np

        recording = sd.rec(
            int(duration * sample_rate),
            samplerate=sample_rate,
            channels=1,
            dtype=np.int16,
        )
        sd.wait()
        return recording.tobytes()
    except Exception as exc:
        logger.warning("Audio capture failed: %s", exc)
        return None


def play_audio(audio_bytes: bytes, sample_rate: int = 16000) -> bool:
    """Play audio bytes. Returns True if completed, False if interrupted."""
    if not is_available():
        return False
    try:
        import sounddevice as sd
        import numpy as np

        from killer.server import voice_state

        audio = np.frombuffer(audio_bytes, dtype=np.int16).reshape(-1, 1)
        voice_state.turn_speaking()
        sd.play(audio, samplerate=sample_rate)
        # Wait with interruption check
        start = time.time()
        duration = len(audio) / sample_rate
        while time.time() - start < duration:
            if voice_state.check_interrupted():
                sd.stop()
                voice_state.turn_done()
                return False
            time.sleep(0.1)
        sd.wait()
        voice_state.turn_done()
        return True
    except Exception as exc:
        logger.warning("Audio playback failed: %s", exc)
        try:
            from killer.server import voice_state

            voice_state.turn_done()
        except Exception:
            pass
        return False


def speak_interruptible(text: str, speak_fn: Callable[[str], None]) -> bool:
    """Speak text with interruption support.

    speak_fn is called with chunks of text. Returns True if completed.
    """
    from killer.server import voice_state

    return voice_state.interruptible_speak(text, speak_fn)


def request_interrupt() -> bool:
    """Request interruption of current speech."""
    from killer.server import voice_state

    return voice_state.request_interrupt()


def get_pipeline_status() -> dict[str, Any]:
    """Return pipeline status."""
    try:
        from killer.server import voice_state

        vs = voice_state.voice_status()
    except Exception:
        vs = {}
    return {
        "available": is_available(),
        "voice_state": vs,
    }


if __name__ == "__main__":
    print(get_pipeline_status())
