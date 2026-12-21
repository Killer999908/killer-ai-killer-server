"""Killer's voice: a deep Edge neural voice plus a metallic, layered effect.

Used by the desktop app, the HUD (/v1/killer/speak) and Telegram voice notes.
ponytail: plain numpy/scipy filters (comb + doubling + ring mod), no DSP library.
Tune with KILLER_VOICE / KILLER_PITCH / KILLER_FX (0 = clean, 1 = default, 2 = heavy).
"""

from __future__ import annotations

import asyncio
import io
import logging
import os
import re
import threading

import numpy as np

VOICE = os.environ.get("KILLER_VOICE", "en-US-ChristopherNeural")
PITCH = os.environ.get("KILLER_PITCH", "-12Hz")
RATE = os.environ.get("KILLER_RATE", "-6%")
# Hindi (Devanagari) read by an English voice comes out mangled: it gets a Hindi voice.
HINDI_VOICE = os.environ.get("KILLER_HINDI_VOICE", "hi-IN-MadhurNeural")


def fx(audio: np.ndarray, sr: int, amount: float | None = None) -> np.ndarray:
    """Metallic resonance + a second, slightly late voice + a faint digital buzz."""
    from scipy.signal import butter, lfilter

    k = float(os.environ.get("KILLER_FX", "1")) if amount is None else amount
    x = audio.mean(axis=1) if audio.ndim > 1 else audio
    x = x.astype(np.float32)
    if k <= 0:
        return x
    d = int(sr * 0.0085)  # ~118 Hz comb = hollow metal-mask ring
    a = np.zeros(d + 1)
    a[0], a[d] = 1.0, -0.5
    comb = lfilter([1.0], a, x)
    late = np.concatenate([np.zeros(int(sr * 0.021), np.float32), x])[
        : len(x)
    ]  # layered "many voices"
    b, a2 = butter(2, 260 / (sr / 2))
    low = lfilter(b, a2, x)
    t = np.arange(len(x)) / sr
    ring = x * np.sin(2 * np.pi * 46 * t)
    y = x + k * (0.32 * comb + 0.28 * late + 0.55 * low + 0.12 * ring)
    peak = float(np.max(np.abs(y))) or 1.0
    return (y / peak * 0.9).astype(np.float32)


def warm() -> None:
    """Import the voice libraries in the background so the first reply isn't late.

    scipy.signal alone took ~40 s to import on a busy PC, and the HUD waited on
    it before speaking the first sentence after every server start.
    """

    def load() -> None:
        try:
            import edge_tts  # noqa: F401
            import scipy.signal  # noqa: F401
            import soundfile  # noqa: F401
        except Exception as exc:  # optional voice extras may be missing
            logging.getLogger(__name__).debug(
                "Killer voice warm-up skipped: %s", exc
            )

    threading.Thread(target=load, name="killer-voice-warm", daemon=True).start()


def synth(text: str, voice: str | None = None) -> tuple[np.ndarray, int]:
    """Text -> (mono float32 audio with the Killer effect, sample rate). Needs internet (Edge TTS)."""
    import edge_tts
    import soundfile as sf

    async def grab() -> bytes:
        buf = b""
        async for chunk in edge_tts.Communicate(
            text,
            HINDI_VOICE if re.search("[\u0900-\u097f]", text) else voice or VOICE,
            rate=RATE,
            pitch=PITCH,
        ).stream():
            if chunk["type"] == "audio":
                buf += chunk["data"]
        return buf

    data, sr = sf.read(io.BytesIO(asyncio.run(grab())), dtype="float32")
    return fx(data, sr), sr


def wav_bytes(
    audio: np.ndarray, sr: int, fmt: str = "WAV", subtype: str | None = None
) -> bytes:
    import soundfile as sf

    out = io.BytesIO()
    sf.write(out, audio, sr, format=fmt, subtype=subtype)
    return out.getvalue()


_SPEECH_STOP = threading.Event()
_WAKE_WORDS = ("hey killer", "ok killer", "killer")


def split_sentences(text: str) -> list[str]:
    """Split text into speakable sentence chunks for low-latency streaming TTS."""
    chunks = [c.strip() for c in re.split(r"(?<=[.!?।])\s+", (text or "").strip()) if c.strip()]
    return chunks or ([text.strip()] if (text or "").strip() else [])


def interrupt_speech() -> None:
    """Barge-in hook: immediately stop active TTS playback."""
    _SPEECH_STOP.set()
    try:
        import sounddevice as sd

        sd.stop()
    except Exception:
        pass


def energy_vad(samples: np.ndarray, threshold: float = 0.015) -> bool:
    """Simple RMS energy voice-activity detector for barge-in / mic gating."""
    if samples.size == 0:
        return False
    rms = float(np.sqrt(np.mean(np.square(samples.astype(np.float32)))))
    return rms >= threshold


def matches_wake_word(transcript: str, wake_words: tuple[str, ...] = _WAKE_WORDS) -> tuple[bool, str]:
    """Check if transcript contains a wake word and return (matched, stripped_command)."""
    low = (transcript or "").strip().lower()
    for w in wake_words:
        if low == w:
            return True, ""
        if low.startswith(w + " ") or low.startswith(w + ","):
            cmd = transcript.strip()[len(w) :].lstrip(" ,:!-")
            return True, cmd
    return False, ""


def speak_streamed(text: str, voice: str | None = None) -> bool:
    """Synthesize and play text sentence-by-sentence, supporting barge-in via interrupt_speech()."""
    _SPEECH_STOP.clear()
    sentences = split_sentences(text)
    if not sentences:
        return True

    try:
        import sounddevice as sd
    except ImportError:
        sd = None

    for sentence in sentences:
        if _SPEECH_STOP.is_set():
            return False
        try:
            audio, sr = synth(sentence, voice=voice)
            if _SPEECH_STOP.is_set():
                return False
            if sd is not None:
                sd.play(audio, sr)
                while sd.get_stream().active:
                    if _SPEECH_STOP.is_set():
                        sd.stop()
                        return False
                    threading.Event().wait(0.05)
                continue
        except Exception:
            pass
        # Offline fallback via voice/tts.py
        try:
            from voice.tts import speak as offline_speak

            offline_speak(sentence)
        except Exception:
            pass
    return not _SPEECH_STOP.is_set()


if __name__ == "__main__":
    import sys

    sr = 24000
    tone = np.sin(2 * np.pi * 220 * np.arange(sr) / sr).astype(np.float32) * 0.5
    y = fx(tone, sr)
    assert (
        y.shape == tone.shape and np.max(np.abs(y)) <= 0.91 and not np.allclose(y, tone)
    )
    assert np.allclose(fx(tone, sr, 0), tone)
    print("killer fx ok")
    if len(sys.argv) > 1:  # python -m killer.killer_voice out.wav "text"
        a, r = synth(
            sys.argv[2] if len(sys.argv) > 2 else "I am Killer. How can I help, sir?"
        )
        open(sys.argv[1], "wb").write(wav_bytes(a, r))
        print("wrote", sys.argv[1])
