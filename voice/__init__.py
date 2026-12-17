"""KILLER voice layer — offline speech recognition (Vosk) + speech synthesis (Piper).

Both are OPTIONAL. If they are not installed, the voice features simply
disable themselves and KILLER still works as a text assistant.
"""


def stt_available() -> bool:
    try:
        import vosk  # noqa: F401
        return True
    except ImportError:
        return False


def tts_available() -> bool:
    import shutil
    return shutil.which("piper") is not None or shutil.which("espeak-ng") is not None
