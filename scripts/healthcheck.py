#!/usr/bin/env python3
"""Check that the Killer stack is healthy. Exit 0 when it is, 1 when not."""

from __future__ import annotations

import json
import sys
import urllib.request

PANEL = "http://127.0.0.1:18789"
PROXY = "http://127.0.0.1:4000"


def get(url: str, timeout: float = 5.0):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8", errors="ignore"))


def main() -> int:
    problems = []
    try:
        health = get(PANEL + "/health")
    except Exception as e:
        print(f"panel health failed: {e}")
        return 1
    for name, ok in (health.get("services") or {}).items():
        if not ok:
            problems.append(f"service down: {name}")
    for name, ok in (health.get("ports") or {}).items():
        if not ok:
            problems.append(f"port down: {name}")
    try:
        proxy = get(PROXY + "/health")
        if proxy.get("status") != "ok":
            problems.append("proxy health is not ok")
    except Exception as e:
        problems.append(f"proxy health failed: {e}")
    if not health.get("vault"):
        problems.append("secret vault (.env.enc) missing")

    print(json.dumps({
        "status": "ok" if not problems else "degraded",
        "problems": problems,
        "services": health.get("services"),
        "ports": health.get("ports"),
    }, indent=2))
    return 0 if not problems else 1


if __name__ == "__main__":
    raise SystemExit(main())
