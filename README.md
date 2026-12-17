# KILLER — offline AI pentest command engine

"Talk to it like Jarvis, it runs the tools for you."

KILLER is a **free, fully offline** assistant that sits on top of Kali Linux.
You type (or speak) a request in natural language — *"scan 10.10.10.5 full"* —
and KILLER parses it, runs the right pentest tool, and shows you the result.

```
KILLER> scan 10.10.10.5 aggressive
[*] -> Port/service scan...
...nmap -A -sV -T4 10.10.10.5...
```

## What you get

| Layer           | What                        | Why                                    |
|-----------------|-----------------------------|----------------------------------------|
| OS              | Kali Linux (or Debian + tools) | free, offline, all tools included    |
| Brain           | Rule parser + optional local LLM (Ollama, qwen2.5:3b) | understands plain English |
| Voice           | Vosk (speech→text) + Piper (text→speech) | talk to it, hands-free     |
| Tools           | nmap, ping, whois, dig, curl, whatweb, nikto, gobuster, ffuf, sqlmap, msf | real pentesting |
| Extensibility   | Plugin system — drop a `.py` file in `plugins/` | grows unlimited features |
| Safety          | Scope guard + confirmation prompts + session logs | professional testing   |

## Quick start (on Kali)

```bash
chmod +x install.sh && ./install.sh     # tools + voice + LLM + RAM tuning
python3 scripts/legacy/killer.py --self-test           # verify the stack
python3 scripts/legacy/killer.py       # text mode
python3 scripts/legacy/killer.py --voice   # voice mode
```

## Commands

```
ping 10.10.10.1          scan example.com
scan 10.10.10.5 full     scan 10.10.10.5 aggressive
whois example.com        dig example.com mx
curl http://example.com  whatweb http://example.com
nikto http://example.com gobuster http://example.com
sqlmap -u http://site/?id=1 --dbs
msf search eternalblue   geoip 8.8.8.8
scope 10.10.10.0/24      timeout 600
status                   help
```

## The roadmap: from script to full "KILLER OS"

This repo is stage 1 of a bigger build. To make it feel like a full OS:

1. **Base OS** — Install Kali (or Debian+`kali-linux-headless` package set) with
   the XFCE desktop on the 4 GB laptop. This repo lives at `~/killer`.
2. **Make it boot-ready** — add `scripts/legacy/killer.py` to autostart: `~/.config/autostart/killer.desktop`
   → `Exec=python3 /home/<you>/killer/scripts/legacy/killer.py`.
3. **RAM plan for 4 GB** — use `qwen2.5:3b` (2 GB), close the browser during
   scans, keep zram swap on, and prefer `-T4` / `-F` scan profiles.
4. **Voice-first** — run `--voice`. Add a hotword ("hey killer") later with
   `openwakeword` (~2 MB model, offline) and pipe it into the STT loop.
5. **Plugin library** — clone this folder's `plugins/` pattern to add:
   subdomain enumeration (amass/subfinder), Wi-Fi audits (aircrack-ng), hash
   cracking (hashcat), password attacks (hydra), report generation (PDF export),
   a "cron" scheduler, Telegram/bot bridge — anything. Every plugin is
   permanent and offline.
6. **Report engine** — every session is already logged in `sessions/`. Extend
   the logger to render markdown/PDF reports automatically.

## Offline behavior

* Rule brain: **no network, no dependencies** — works on day one.
* LLM brain: model downloaded once (qwen2.5:3b, ~2 GB) then fully offline.
* Voice: Vosk + Piper models are local. Microphone required for STT only.
* Everything else (tools, plugins, logs) is 100% local.

## Low-RAM notes

* Total RAM used at idle: **~2.4 GB** (LLM 2 GB + voice + OS).
* During scans, KILLER offloads nothing extra; keep the LLM unloaded for
  big scans by editing `config.yaml` → `llm.enabled: false`, or stop ollama
  with `ollama stop qwen2.5:3b`.
* 3B models are the practical ceiling for 4 GB RAM laptops (Q4 quant).

## Extending: add a feature in 5 lines

```python
# plugins/myfeature.py
class PLUGIN:
    name = "myfeature"
    description = "does something"
    patterns = ["myfeature", "do something"]
    def run(self, args, executor, session):
        print("doing it:", args)
```

Drop it in `plugins/`, restart KILLER. Done — that's the "unlimited features" loop.

## Safety defaults

* Declare scope: `scope 10.10.10.0/24` — KILLER refuses targets outside it.
* Active scans ask for confirmation first (disable with `confirm_scans: false`).
* Every command + result is written to `sessions/`.
* Use only against systems you are authorized to test.
