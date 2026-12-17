"""Offline text-to-speech. Uses Piper (natural voice) if installed,
else espeak-ng. Both are installed by install.sh.
"""
import shutil
import subprocess


def speak(text: str, voice_model: str | None = None) -> None:
    text = (text or "").strip()
    if not text:
        return
    try:
        if shutil.which("piper"):
            cmd = ["piper", "--output-raw"]
            if voice_model:
                cmd += ["--model", voice_model]
            proc = subprocess.Popen(
                cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
            player = subprocess.Popen(
                ["aplay", "-q", "-r", "22050", "-f", "S16_LE", "-t", "raw", "-"],
                stdin=proc.stdout)
            proc.stdout.close()
            proc.communicate(text)
            player.wait()
            return
        if shutil.which("espeak-ng"):
            subprocess.run(["espeak-ng", "-v", "en-us", text],
                           check=False, timeout=60)
            return
        if shutil.which("espeak"):
            subprocess.run(["espeak", text], check=False, timeout=60)
            return
        print(f"[tts] (no TTS engine) {text}")
    except Exception:
        pass  # never crash the main loop over voice
