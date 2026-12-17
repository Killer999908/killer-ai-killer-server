"""KILLER Executor — runs tool commands safely.

Features:
  * per-tool timeouts (default from config)
  * scope guard: targets outside the declared scope are rejected
  * output is capped (no context flooding)
  * every run is logged to the session file
"""
import ipaddress
import re
import shlex
import subprocess
import time
from pathlib import Path


def _host_in_scope(target: str, scope: str) -> bool:
    """Return True if target is inside scope. scope can be a CIDR or a domain."""
    scope = (scope or "").strip()
    if not scope:
        return True  # no scope declared -> allow (user accepted responsibility)
    # IP / CIDR comparison
    try:
        ip = ipaddress.ip_address(target.split("/")[0])
        try:
            net = ipaddress.ip_network(scope, strict=False)
            return ip in net
        except ValueError:
            pass
    except ValueError:
        pass
    # domain suffix comparison
    t = target.lower().rstrip(".")
    s = scope.lower().strip("*").rstrip(".")
    if "." not in t:
        return False
    return t == s or t.endswith("." + s)


class Executor:
    ACTIVE = {"nmap", "nikto", "gobuster", "ffuf", "sqlmap", "msf"}

    def __init__(self, cfg: dict, logger=None):
        self.cfg = cfg
        self.scope = (cfg.get("scope") or "").strip()
        self.confirm = bool(cfg.get("confirm_scans", True))
        self.max_output = int(cfg.get("max_output_lines", 120))
        self.tool_timeout = int(cfg.get("tool_timeout", 240))
        self.logger = logger

    def check_scope(self, target: str) -> tuple[bool, str]:
        if target and not _host_in_scope(target, self.scope):
            return False, (f"[!] Target {target} is OUTSIDE declared scope "
                           f"{self.scope!r}. Use 'scope <value>' to change it.")
        return True, ""

    def available(self, tool: str) -> bool:
        import shutil
        return shutil.which(tool) is not None

    def run(self, tool: str, args: list[str], target: str | None = None,
            timeout: int | None = None) -> dict:
        ok, why = self.check_scope(target)
        if not ok:
            return {"ok": False, "tool": tool, "output": why,
                    "exit": -1, "duration": 0.0, "blocked": True}

        if tool in self.ACTIVE and self.confirm and target:
            print(f"[?] Run {tool} against {target}? [Y/n] ", end="", flush=True)
            try:
                ans = input().strip().lower()
            except EOFError:
                ans = ""
            if ans and ans not in ("y", "yes", ""):
                return {"ok": False, "tool": tool,
                        "output": "[!] Skipped by user.", "exit": -2,
                        "duration": 0.0, "blocked": True}

        cmd = [tool, *args]
        cmdline = shlex.join(cmd)
        if self.logger:
            self.logger.command(cmdline + (f"   # target={target}" if target else ""))

        t0 = time.time()
        try:
            proc = subprocess.run(
                cmd, capture_output=True, text=True, timeout=timeout or self.tool_timeout)
            out = (proc.stdout or "") + (("\n[stderr]\n" + proc.stderr) if proc.stderr.strip() else "")
            lines = out.splitlines()
            if len(lines) > self.max_output:
                out = "\n".join(lines[:self.max_output]) + \
                      f"\n... [{len(lines) - self.max_output} more lines truncated]"
            if self.logger:
                self.logger.result(f"{tool} exit={proc.returncode} in "
                                   f"{time.time() - t0:.1f}s ({len(lines)} lines)")
            return {"ok": proc.returncode == 0, "tool": tool, "output": out,
                    "exit": proc.returncode, "duration": round(time.time() - t0, 1)}
        except subprocess.TimeoutExpired:
            msg = (f"[!] {tool} timed out after "
                   f"{timeout or self.tool_timeout}s (raise with 'timeout <secs>').")
            if self.logger:
                self.logger.result(f"{tool} TIMEOUT")
            return {"ok": False, "tool": tool, "output": msg,
                    "exit": -3, "duration": round(time.time() - t0, 1)}
        except FileNotFoundError:
            msg = f"[!] {tool} is not installed. Run ./install.sh"
            return {"ok": False, "tool": tool, "output": msg,
                    "exit": -4, "duration": 0.0}
        except Exception as e:  # noqa: BLE001
            return {"ok": False, "tool": tool, "output": f"[!] {tool} error: {e}",
                    "exit": -5, "duration": round(time.time() - t0, 1)}
