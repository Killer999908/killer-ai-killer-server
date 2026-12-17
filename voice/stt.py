"""Offline speech-to-text with Vosk.

Setup (done by install.sh):
    pip install vosk pyaudio
    download a model, e.g. vosk-model-small-en-us-0.15 (~40 MB)
    place it in ~/.killer/models/vosk
"""
import json
import queue
import sys
import threading


def listen_once(model_dir: str, timeout_s: float = 8.0, lang_hint: str = "en") -> str | None:
    """Record one phrase, return recognized text (or None)."""
    try:
        import vosk
        import pyaudio
    except ImportError:
        print("[!] Voice input unavailable: run ./install.sh (vosk + pyaudio)")
        return None

    from vosk import Model, KaldiRecognizer
    model = Model(model_dir)
    rec = KaldiRecognizer(model, 16000)

    p = pyaudio.PyAudio()
    stream = p.open(format=pyaudio.paInt16, channels=1, rate=16000,
                    input=True, frames_per_buffer=4000)
    print("[mic] Listening... (speak now)", flush=True)

    q: queue.Queue = queue.Queue()

    def _read():
        try:
            while True:
                data = stream.read(4000, exception_on_overflow=False)
                q.put(data)
        except Exception:
            pass

    t = threading.Thread(target=_read, daemon=True)
    t.start()

    import time
    started = time.time()
    silence = time.time()
    result_text = ""
    try:
        while time.time() - started < timeout_s:
            try:
                data = q.get(timeout=0.3)
            except queue.Empty:
                if result_text and time.time() - silence > 1.2:
                    break
                continue
            if rec.AcceptWaveform(data):
                res = json.loads(rec.Result())
                text = res.get("text", "").strip()
                if text:
                    result_text += " " + text
                    silence = time.time()
                break  # end of phrase
            else:
                partial = json.loads(rec.PartialResult()).get("partial", "")
                if partial:
                    silence = time.time()
    finally:
        stream.stop_stream(); stream.close(); p.terminate()

    if not result_text:
        res = json.loads(rec.FinalResult())
        result_text = res.get("text", "").strip()
    return result_text or None
