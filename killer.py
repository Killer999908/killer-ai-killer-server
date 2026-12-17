#!/usr/bin/env python3
"""KILLER — offline AI-powered pentest command engine.

Usage:
    python3 killer.py                 interactive mode
    python3 killer.py --once "nmap 10.0.0.1"   run one command, exit
    python3 killer.py --scope 10.0.0.0/24      declare scope at startup
    python3 killer.py --voice                 voice input loop (needs vosk)
    python3 killer.py --self-test             check the whole stack
"""
import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

BANNER = r"""
  _  __ _  ___ ___ _____ ____
 | |/ /| |/ (_) _ \_   _|  _ \  KILLER v1.0
 | ' / | ' < | | | | || | | | | |  offline pentest command engine
 | . \ | . \ | |_| || | | |_| |  "talk to it like Jarvis"
 |_|\_\|_|\_\_|___/ |_| |____/   free - offline - plugin-powered
"""

HELP_TEXT = """
COMMANDS (natural language or direct tool calls):
  ping <host>                is a host alive?
  scan <ip/domain>           nmap port scan (fast / full / aggressive)
  whois <domain>             registration info
  dig <domain> [mx|ns|txt]   DNS records
  curl <url>                 HTTP headers
  whatweb <url>              web tech fingerprint
  nikto <url>                web vulnerability scan
  gobuster <url>             directory brute-force
  ffuf <url> -w <wordlist>   fuzzing
  sqlmap -u <url>            SQL injection test
  msf search <name>          Metasploit module search
  geoip <ip>                 country lookup (example plugin)
  timeout <secs>             change tool timeout (default 240)
  scope <value>              declare/change scope (CIDR or domain)
  status                     loaded tools + plugins
  help                       this help
  exit / quit                leave KILLER
"""


def load_config(path: Path) -> dict:
    cfg = {"scope": "", "confirm_scans": True, "tool_timeout": 240,
           "max_output_lines": 120, "wordlist": "/usr/share/wordlists/dirb/common.txt",
           "llm": {"enabled": True, "host": "localhost:11434", "model": "qwen2.5:3b"},
           "voice": {"stt_model_dir": str(Path.home() / ".killer/models/vosk"),
                     "tts_model": None}}
    if path.exists():
        try:
            import yaml
            loaded = yaml.safe_load(path.read_text()) or {}
            for k, v in loaded.items():
                if isinstance(v, dict) and isinstance(cfg.get(k), dict):
                    cfg[k].update(v)
                else:
                    cfg[k] = v
        except ImportError:
            print("[!] PyYAML not installed — using default config.")
        except Exception as e:
            print(f"[!] Config parse error ({e}) — using defaults.")
    return cfg


class Session:
    """Per-shell state passed to adapters and plugins."""

    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.last_raw = ""
        self.last_target = None
        self.last_result = None


def self_test(cfg: dict) -> int:
    from core.executor import Executor
    from core.logger import SessionLogger
    from core.plugins import PluginManager
    from voice import stt_available, tts_available
    log = SessionLogger("sessions")
    ex = Executor(cfg, log)
    print(BANNER)
    print("[*] SELF TEST")
    checks = [
        ("nmap", ex.available("nmap")),
        ("ping", ex.available("ping")),
        ("whois", ex.available("whois")),
        ("dig", ex.available("dig")),
        ("curl", ex.available("curl")),
        ("whatweb", ex.available("whatweb")),
        ("nikto", ex.available("nikto")),
        ("gobuster", ex.available("gobuster")),
        ("ffuf", ex.available("ffuf")),
        ("sqlmap", ex.available("sqlmap")),
        ("msfconsole", ex.available("msfconsole")),
        ("LLM (ollama)", ex.available("ollama")),
        ("voice STT (vosk)", stt_available()),
        ("voice TTS (piper/espeak)", tts_available()),
    ]
    for name, ok in checks:
        print(f"  {'[OK ]' if ok else '[NO ]'} {name}")
    pm = PluginManager()
    plugs = pm.load_all()
    print(f"  plugins loaded: {plugs or 'none'}")
    log.close()
    print("[*] Self-test done.")
    return 0


def main():
    ap = argparse.ArgumentParser(description="KILLER pentest command engine")
    ap.add_argument("--once", help="run a single command and exit")
    ap.add_argument("--scope", help="declare scope (CIDR or domain)")
    ap.add_argument("--voice", action="store_true", help="voice input loop")
    ap.add_argument("--self-test", action="store_true", help="check the stack")
    args = ap.parse_args()

    root = Path(__file__).resolve().parent
    cfg = load_config(root / "config.yaml")
    if args.scope:
        cfg["scope"] = args.scope

    if args.self_test:
        return self_test(cfg)

    from core.brain import Brain
    from core.executor import Executor
    from core.logger import SessionLogger
    from core.plugins import PluginManager
    from tools.recon import (CurlAdapter, DigAdapter, NmapAdapter,
                             PingAdapter, TracerouteAdapter, WhoisAdapter)
    from tools.web import (FfufAdapter, GobusterAdapter, NiktoAdapter,
                           SqlmapAdapter, WhatWebAdapter)
    from tools.msf import MsfAdapter

    log = SessionLogger(root / "sessions")
    session = Session(cfg)
    ex = Executor(cfg, log)
    brain = Brain(cfg)
    pm = PluginManager()
    pm.load_all()

    adapters = {
        "nmap": NmapAdapter(ex), "ping": PingAdapter(ex),
        "whois": WhoisAdapter(ex), "dig": DigAdapter(ex),
        "curl": CurlAdapter(ex), "traceroute": TracerouteAdapter(ex),
        "whatweb": WhatWebAdapter(ex), "nikto": NiktoAdapter(ex),
        "gobuster": GobusterAdapter(ex), "ffuf": FfufAdapter(ex),
        "sqlmap": SqlmapAdapter(ex), "msf": MsfAdapter(ex),
    }

    print(BANNER)
    if brain.llm_enabled and brain.llm_available():
        print(f"[*] Brain: LLM mode ({brain.llm_model}) — natural language ON")
    else:
        print("[*] Brain: rule mode (offline, no LLM needed) — "
              + ("install ollama + a model for smarter parsing" if brain.llm_enabled else ""))
    print(f"[*] Scope: {cfg['scope'] or 'not declared (you accept responsibility)'}")
    print(f"[*] Tools: {len(adapters)} adapters, {len(pm.plugins)} plugins. Type 'help'.")

    if args.once:
        return handle(session, ex, brain, pm, adapters, args.once)

    if args.voice:
        print("[*] Voice mode. Say 'exit' to quit.")
        from voice.stt import listen_once
        while True:
            text = listen_once(cfg["voice"]["stt_model_dir"])
            if not text:
                continue
            print(f"[you] {text}")
            if handle(session, ex, brain, pm, adapters, text) is False:
                break
        return 0

    while True:
        try:
            raw = input("KILLER> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n[*] Shutting down. Sessions saved in sessions/")
            break
        if not raw:
            continue
        if handle(session, ex, brain, pm, adapters, raw) is False:
            break
    log.close()
    return 0


def handle(session, ex, brain, pm, adapters, raw: str) -> bool | None:
    """Handle one command. Returns False to exit, True/None otherwise."""
    session.last_raw = raw
    low = raw.lower().strip()

    # meta commands first
    if low in ("exit", "quit", "bye", "goodbye", "shutdown", "stop"):
        print("[*] Shutting down. Sessions saved in sessions/")
        return False
    if low.startswith("help") or low in ("commands", "usage", "?"):
        print(HELP_TEXT)
        return True
    if low.startswith("status") or low in ("tools", "features", "capabilities"):
        print(f"[*] Tools: {', '.join(sorted(adapters))}")
        print(f"[*] Plugins: {pm.list_plugins() or 'none'}")
        print(f"[*] Scope: {ex.scope or 'none'}")
        print(f"[*] Timeout: {ex.tool_timeout}s | Confirm scans: {ex.confirm}")
        print(f"[*] LLM brain: {'enabled' if brain.llm_enabled else 'disabled'}")
        return True
    if low.startswith("scope "):
        ex.scope = raw[6:].strip()
        print(f"[*] Scope set to: {ex.scope or 'none'}")
        return True
    if low.startswith("timeout "):
        try:
            ex.tool_timeout = int(raw.split()[1])
            print(f"[*] Tool timeout set to {ex.tool_timeout}s")
        except (ValueError, IndexError):
            print("[!] usage: timeout <seconds>")
        return True
    if low.startswith("say ") or low.startswith("speak "):
        from voice.tts import speak
        speak(raw.split(maxsplit=1)[1])
        return True

    # plugin match
    plug, name = pm.find(raw)
    if plug:
        args = raw.split()[1:]
        try:
            plug.run(args, ex, session)
        except Exception as e:  # noqa: BLE001
            print(f"[!] Plugin {name} error: {e}")
        return True

    # brain parse
    parsed = brain.parse(raw)
    tool = parsed.get("tool")
    if tool is None:
        print("[?] Not sure what to do. Try 'help' or a direct command like "
              "'nmap 10.0.0.1'.")
        return True

    target = parsed.get("target") or session.last_target
    flags = parsed.get("flags") or []
    if parsed.get("direct_args"):
        flags = parsed["direct_args"]
    if target:
        flags = [f for f in flags if f != target]  # avoid duplicate target tokens

    if tool in ("exit",):
        return False

    adapter = adapters.get(tool)
    if adapter is None:
        print(f"[!] Adapter for '{tool}' not loaded.")
        return True
    if not ex.available(tool):
        print(f"[!] Tool '{tool}' is not installed. Run ./install.sh")
        return True

    print(f"[*] -> {adapter.description}")
    result = adapter.run(flags, target, session)
    session.last_result = result
    if target:
        session.last_target = target

    print(result.get("output", ""))
    if result.get("blocked"):
        pass
    else:
        dur = result.get("duration", 0)
        code = result.get("exit", "?")
        if result.get("ok"):
            print(f"[+] {result.get('tool')} finished in {dur}s (exit {code})")
        else:
            print(f"[-] {result.get('tool')} finished with issues in {dur}s (exit {code})")
    return True


if __name__ == "__main__":
    sys.exit(main())