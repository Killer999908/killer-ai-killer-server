"""KILLER session logger — every command and result is saved to a dated session file."""
import datetime
import os
from pathlib import Path


class SessionLogger:
    def __init__(self, log_dir: str = "sessions"):
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        self.path = self.log_dir / f"session_{stamp}.log"
        self._fh = open(self.path, "a", encoding="utf-8")

    def log(self, text: str):
        line = f"[{datetime.datetime.now().strftime('%H:%M:%S')}] {text}"
        self._fh.write(line + "\n")
        self._fh.flush()

    def command(self, raw: str):
        self.log(f"CMD  > {raw}")

    def result(self, text: str):
        self.log(f"RES  > {text}")

    def close(self):
        try:
            self._fh.close()
        except Exception:
            pass
