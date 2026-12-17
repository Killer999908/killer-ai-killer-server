#!/usr/bin/env python3
"""Rotate Killer log files that grow over a size limit.

Runs from the killer-logrotate systemd timer (daily). Keeps a few numbered
older copies per file, e.g. autopilot.log -> autopilot.log.1 .. .3.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path


def rotate_file(path: Path, max_bytes: int, keep: int) -> bool:
    try:
        size = path.stat().st_size
    except OSError:
        return False
    if size <= max_bytes:
        return False
    if keep <= 0:
        path.unlink(missing_ok=True)
        return True
    oldest = path.with_name(f"{path.name}.{keep}")
    if oldest.exists():
        oldest.unlink()
    for i in range(keep - 1, 0, -1):
        src = path.with_name(f"{path.name}.{i}")
        if src.exists():
            src.replace(path.with_name(f"{path.name}.{i + 1}"))
    path.replace(path.with_name(f"{path.name}.1"))
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", default=os.path.expanduser("~/.openclaw"))
    parser.add_argument("--max-bytes", type=int, default=5 * 1024 * 1024)
    parser.add_argument("--keep", type=int, default=3)
    args = parser.parse_args()

    directory = Path(args.dir)
    if not directory.is_dir():
        print(f"Log directory not found: {directory}")
        return 1
    rotated = []
    for path in sorted(directory.glob("*.log")):
        if path.is_file() and rotate_file(path, args.max_bytes, args.keep):
            rotated.append(path.name)
    print("Rotated: " + (", ".join(rotated) if rotated else "none"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
