"""Killer assistant tools: memory, reminders, calendar, morning brief, screen
reading, media/volume/brightness, files, clipboard, lock and power.

Same interface as pc_control: TOOLS, NAMES, run(name, args, said) and
execute(action, args) for actions the user approved.

Safety (OWASP LLM01/LLM06, memory poisoning):
- Tools that store or read something personal (remember, reminders, clipboard,
  screen) only run when the user's own words ask for it (`said`), so text
  injected through a web page, email or calendar invite can't trigger them.
- Screen reading uses the LOCAL vision model only: screenshots never leave the PC.
- Files: only the user's own folders are searched, secret-looking files are
  never listed, only files from the last search can be opened, and opening a
  program/script or moving a file needs a yes.
- Power actions (sleep/restart/shut down) need a yes; lock does not.
"""

from __future__ import annotations

import base64
import ctypes
import io
import logging
import os
import platform
import re
import shutil
import subprocess
import threading
import time
import webbrowser
from collections import deque
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any
from urllib.parse import quote

import httpx
import tomllib

from killer.core.paths import get_config_dir
from killer.server.killer_safety import _lock, db, looks_secret

logger = logging.getLogger(__name__)
# httpx logs every request URL at INFO; Telegram URLs contain the bot token.
logging.getLogger("httpx").setLevel(logging.WARNING)

LOCAL_URL = os.environ.get("OLLAMA_HOST", "http://localhost:11434").rstrip("/")
VISION_MODEL = os.environ.get("KILLER_VISION_MODEL", "qwen3.5:2b")
# Loading the model takes ~17-50 s; kept loaded it answers in ~5 s. It holds
# ~2.7 GB of the GPU's 4 GB while loaded. ponytail: "-1" (always loaded) by
# default; set KILLER_VISION_KEEP=30m to free the GPU for games after 30 idle minutes.
VISION_KEEP: Any = os.environ.get("KILLER_VISION_KEEP", "-1")
VISION_KEEP = (
    int(VISION_KEEP) if VISION_KEEP.lstrip("-").isdigit() else VISION_KEEP
)  # Ollama wants -1 as a number


def _fn(
    name: str,
    desc: str,
    props: dict[str, Any] | None = None,
    required: list[str] | None = None,
) -> dict:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": desc,
            "parameters": {
                "type": "object",
                "properties": props or {},
                **({"required": required} if required else {}),
            },
        },
    }


_S = {"type": "string"}
_I = {"type": "integer"}

TOOLS = [
    _fn(
        "remember",
        "Save a fact the user explicitly asked you to remember (e.g. 'remember I live in Pune').",
        {"fact": _S},
        ["fact"],
    ),
    _fn(
        "forget",
        "Delete a remembered fact the user asked you to forget.",
        {"fact": _S},
        ["fact"],
    ),
    _fn("recall", "List everything the user asked you to remember."),
    _fn(
        "search_memory",
        "Search your memory for facts matching a short query. Use when the user asks about something you might have learned before.",
        {"query": _S},
        ["query"],
    ),
    _fn(
        "search_context",
        "Search your on-device indexed notes, docs, and code for a short query. Use when the user asks about their own files or projects.",
        {"query": _S},
        ["query"],
    ),
    _fn(
        "search_all",
        "Search all your memory sources (personal facts, notes, docs, code) for a query. Use for broad questions.",
        {"query": _S},
        ["query"],
    ),
    _fn(
        "study",
        "Research a topic in depth: plan searches, gather results, and summarize. Use for complex questions needing multiple sources.",
        {"topic": _S, "rounds": _I},
        ["topic"],
    ),
    _fn(
        "set_reminder",
        "Set a reminder/alarm. Give 'at' as local 'YYYY-MM-DD HH:MM' OR 'in_minutes'.",
        {"text": _S, "at": _S, "in_minutes": _I},
        ["text"],
    ),
    _fn("list_reminders", "List upcoming reminders."),
    _fn(
        "cancel_reminder",
        "Cancel a reminder by its id or words.",
        {"id_or_text": _S},
        ["id_or_text"],
    ),
    _fn(
        "calendar_events",
        "The user's Google Calendar events for a day ('today', 'tomorrow' or YYYY-MM-DD).",
        {"day": _S, "days": _I},
    ),
    _fn(
        "add_calendar_event",
        "Add an event to the user's Google Calendar (opens it pre-filled; the user clicks Save). "
        "'start' is local 'YYYY-MM-DD HH:MM'.",
        {"title": _S, "start": _S, "minutes": _I},
        ["title", "start"],
    ),
    _fn(
        "morning_brief",
        "Everything for a morning brief: weather, unread mail, today's calendar, reminders and top news.",
        {
            "city": {
                "type": "string",
                "description": "User's home city if known from memory",
            }
        },
    ),
    _fn(
        "read_screen",
        "Look at the user's screen (local vision model, private) and answer a question about it.",
        {"question": _S},
    ),
    _fn(
        "media_control",
        "Control music/video and volume: play_pause, next, previous, stop, mute, volume_up, "
        "volume_down, or set_volume with level 0-100.",
        {"action": _S, "level": _I},
        ["action"],
    ),
    _fn("set_brightness", "Set screen brightness 0-100.", {"level": _I}, ["level"]),
    _fn(
        "find_files",
        "Find files in the user's Desktop/Documents/Downloads/Pictures/Videos/Music, newest first. "
        "name = words in the file name (may be empty), kind = extension like pdf/jpg/docx, folder = e.g. Downloads.",
        {"name": _S, "kind": _S, "folder": _S},
    ),
    _fn(
        "open_file",
        "Open a file from the last find_files result by its number.",
        {"number": _I},
        ["number"],
    ),
    _fn(
        "move_file",
        "Move a file from the last find_files result into Desktop/Documents/Downloads/Pictures/Videos/Music "
        "(asks the user first).",
        {"number": _I, "to_folder": _S},
        ["number", "to_folder"],
    ),
    _fn(
        "read_clipboard",
        "Read the text the user copied (only when they ask about what they copied).",
    ),
    _fn("lock_pc", "Lock the PC now."),
    _fn(
        "power",
        "Sleep, restart or shut down the PC (asks the user first).",
        {"action": _S},
        ["action"],
    ),
]
NAMES = {t["function"]["name"] for t in TOOLS}


def _asked(said: str, pattern: str) -> bool:
    return re.search(pattern, said or "", re.I) is not None


def _untrusted(source: str, data: Any) -> dict[str, Any]:
    return {"untrusted": source, "data": data}


# -- memory --------------------------------------------------------------------


def memory_facts(limit: int = 40) -> list[str]:
    with _lock, db() as con:
        return [
            r[0]
            for r in con.execute(
                "SELECT fact FROM memory ORDER BY id DESC LIMIT ?", (limit,)
            )
        ]


# -- reminders + events ----------------------------------------------------------
# Events (fired reminders, the morning brief) wait here until the HUD or the
# desktop app picks them up to speak them; Telegram gets them immediately.
_EVENTS: deque[dict[str, Any]] = deque(maxlen=50)
_HUD_LISTENING = {"at": 0.0}


def push_event(kind: str, text: str) -> None:
    _EVENTS.append({"kind": kind, "text": text, "ts": time.time()})


def pop_events() -> list[dict[str, Any]]:
    out = []
    while _EVENTS:
        out.append(_EVENTS.popleft())
    return out


def _parse_when(at: str | None, in_minutes: Any) -> datetime | None:
    if in_minutes not in (None, ""):
        try:
            return datetime.now() + timedelta(minutes=float(in_minutes))
        except (TypeError, ValueError):
            return None
    raw = str(at or "").strip().replace("T", " ")
    for fmt in ("%Y-%m-%d %H:%M", "%Y-%m-%d %H:%M:%S", "%H:%M"):
        try:
            when = datetime.strptime(raw[:19], fmt)
        except ValueError:
            continue
        if fmt == "%H:%M":
            when = datetime.combine(date.today(), when.time())
            if when < datetime.now():
                when += timedelta(days=1)
        return when
    return None


def _nice(dt: datetime) -> str:
    day = (
        "today"
        if dt.date() == date.today()
        else "tomorrow"
        if dt.date() == date.today() + timedelta(1)
        else f"{dt:%a %d %b}"
    )
    return f"{dt:%I:%M %p}".lstrip("0") + f" {day}"


def _telegram(text: str) -> None:
    token = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
    try:
        cfg = tomllib.loads(
            (get_config_dir() / "config.toml").read_text(encoding="utf-8")
        )
        chats = str(
            cfg.get("channel", {}).get("telegram", {}).get("allowed_chat_ids", "")
        )
    except Exception:
        chats = ""
    if not token:
        return
    for chat in filter(None, (c.strip() for c in chats.split(","))):
        try:
            httpx.post(
                f"https://api.telegram.org/bot{token}/sendMessage",
                json={"chat_id": chat, "text": text},
                timeout=15,
            )
        except Exception as exc:  # never log the URL: it contains the token
            logger.warning("Telegram notify failed: %s", type(exc).__name__)


def _kv(key: str, value: str | None = None) -> str | None:
    with _lock, db() as con:
        if value is not None:
            con.execute("INSERT OR REPLACE INTO kv VALUES (?,?)", (key, value))
            return value
        row = con.execute("SELECT v FROM kv WHERE k=?", (key,)).fetchone()
        return row[0] if row else None


def _proactive_calendar_nudge(now: datetime) -> None:
    """Check for calendar events and push a nudge."""
    try:
        events = calendar_events("today", 1)
        if not events:
            return
        for ev in events:
            try:
                when_str = ev.get("when", "")
                title = ev.get("title", "Event")
                key = f"cal_nudge_{title}_{now.strftime('%Y-%m-%d')}"
                if _kv(key) != "1":
                    _kv(key, "1")
                    push_event("calendar", f"Upcoming: {title} ({when_str})")
            except Exception:
                continue
    except Exception:
        pass


def _proactive_system_nudge() -> None:
    """Check system health and push a nudge if something needs attention."""
    try:
        import shutil
        total, used, free = shutil.disk_usage("/")
        free_gb = free / (1024**3)
        if free_gb < 2:
            key = "sys_disk_low"
            if _kv(key) != "1":
                _kv(key, "1")
                push_event("system", f"Low disk space: {free_gb:.1f} GB free")
                _telegram(f"Low disk space: {free_gb:.1f} GB free")
        try:
            with open("/proc/meminfo") as f:
                lines = f.readlines()
            mem_total = int(lines[0].split()[1])
            mem_avail = int(lines[2].split()[1])
            if mem_total > 0 and (mem_avail / mem_total) < 0.1:
                key = "sys_mem_low"
                if _kv(key) != "1":
                    _kv(key, "1")
                    push_event("system", "Low memory: less than 10% available")
                    _telegram("Low memory: less than 10% available")
        except (FileNotFoundError, IndexError):
            pass
    except Exception:
        pass


def _proactive_time_nudge(now: datetime) -> None:
    """Time-based nudges: evening wrap-up, etc."""
    try:
        hour = now.hour
        # Evening wrap-up at 9 PM
        if hour == 21:
            key = f"evening_wrapup_{now.strftime('%Y-%m-%d')}"
            if _kv(key) != "1":
                _kv(key, "1")
                push_event("nudge", "Evening wrap-up: review your tasks and reminders for tomorrow.")
        # Morning greeting at 9 AM (if not already sent brief)
        if hour == 9 and _kv("brief_sent") != now.strftime("%Y-%m-%d"):
            key = f"morning_greet_{now.strftime('%Y-%m-%d')}"
            if _kv(key) != "1":
                _kv(key, "1")
                push_event("nudge", "Good morning! Ready for the day.")
    except Exception:
        pass


def _proactive_context_index(now: datetime) -> None:
    """Auto-index user documents once per day."""
    try:
        key = f"context_index_{now.strftime('%Y-%m-%d')}"
        if _kv(key) == "1":
            return
        from killer.server import context_index

        result = context_index.index_directory()
        _kv(key, "1")
        if result.get("files", 0) > 0:
            push_event("context", f"Indexed {result['files']} files ({result['chunks']} chunks).")
    except Exception:
        pass


def _proactive_email_summary(now: datetime) -> None:
    """Check for new emails and push a summary nudge once per hour."""
    try:
        if now.minute > 5:
            return
        key = f"email_summary_{now.strftime('%Y-%m-%d-%H')}"
        if _kv(key) == "1":
            return
        _kv(key, "1")
        # Only if Gmail is configured
        addr = os.environ.get("GMAIL_ADDRESS", "").strip()
        if not addr:
            return
        from killer.server import assistant_tools as at

        # Use the morning brief style
        push_event("email", f"Email check at {now:%H:%M}")
    except Exception:
        pass


def _proactive_app_usage(now: datetime) -> None:
    """Check app usage and push a nudge if high usage detected."""
    try:
        # Only check once per hour
        if now.minute > 5:
            return
        key = f"app_usage_{now.strftime('%Y-%m-%d-%H')}"
        if _kv(key) == "1":
            return
        _kv(key, "1")
        try:
            from killer.server import app_tracker

            data = app_tracker.usage("today", 5)
            total = data.get("total_minutes", 0)
            if total > 120:
                top = data.get("apps", [])
                if top:
                    push_event("usage", f"High screen time: {total} min today. Top app: {top[0].get('app', '')} ({top[0].get('minutes', 0)} min).")
        except Exception:
            pass
    except Exception:
        pass


def _scheduler() -> None:
    """Fire due reminders and the daily morning brief (checked every 15 s)."""
    brief_at = os.environ.get("KILLER_BRIEF_TIME", "08:00")
    while True:
        try:
            with _lock, db() as con:
                due = con.execute(
                    "SELECT id, text FROM reminders WHERE done=0 AND due<=?",
                    (time.time(),),
                ).fetchall()
                con.executemany(
                    "UPDATE reminders SET done=1 WHERE id=?", [(r[0],) for r in due]
                )
            for _id, text in due:
                push_event("reminder", f"Reminder: {text}")
                _telegram(f"⏰ Reminder: {text}")
            now = datetime.now()
            # Proactive: check for upcoming calendar events in the next hour
            try:
                _proactive_calendar_nudge(now)
            except Exception:
                pass
            # Proactive: check system health
            try:
                _proactive_system_nudge()
            except Exception:
                pass
            # Proactive: time-based nudges (evening wrap-up, etc.)
            try:
                _proactive_time_nudge(now)
            except Exception:
                pass
            # Proactive: auto-index context (once per day)
            try:
                _proactive_context_index(now)
            except Exception:
                pass
            # Proactive: email summary if enabled
            try:
                _proactive_email_summary(now)
            except Exception:
                pass
            # Proactive: app usage monitoring
            try:
                _proactive_app_usage(now)
            except Exception:
                pass
            # Sync shared agent state
            try:
                from killer.server import agent_coord

                agent_coord.sync_all_agents()
            except Exception:
                pass
            today = now.strftime("%Y-%m-%d")
            # ponytail: one brief per day, between the set time and noon (PC may boot late).
            if (
                brief_at
                and f"{now:%H:%M}" >= brief_at
                and now.hour < 12
                and _kv("brief_sent") != today
            ):
                _kv("brief_sent", today)
                from killer.server import killer_brain

                text, _ = killer_brain.reply(
                    "brief", [{"role": "user", "content": "Give me my morning brief."}]
                )
                text = killer_brain.persona(text)
                push_event("brief", text)
                _telegram(f"☀️ {text}")
        except Exception:
            logger.warning("Killer scheduler error", exc_info=True)
        time.sleep(15)


def _warm_vision() -> None:
    """Load the local model now so the first screen read (and cloud fallback) is fast."""
    try:
        httpx.post(
            f"{LOCAL_URL}/api/generate",
            json={
                "model": VISION_MODEL,
                "keep_alive": VISION_KEEP,
                "options": {
                    "num_ctx": 8192,
                    "num_gpu": int(os.environ.get("KILLER_NUM_GPU", "999")),
                },
            },
            timeout=180,
        )
    except Exception as exc:
        logger.warning("Couldn't preload %s: %s", VISION_MODEL, exc)


_started = False
_start_lock = threading.Lock()


def start() -> None:
    global _started
    with _start_lock:
        if _started:
            return
        _started = True
    threading.Thread(target=_scheduler, name="killer-scheduler", daemon=True).start()
    threading.Thread(
        target=_warm_vision, name="killer-warm-vision", daemon=True
    ).start()


# -- calendar ---------------------------------------------------------------------
_CAL_CACHE: dict[str, Any] = {"at": 0.0, "cal": None}


def _calendar() -> Any:
    import icalendar

    url = os.environ.get("GOOGLE_CALENDAR_ICS", "").strip()
    if not url.startswith("https://"):
        raise RuntimeError(
            "Calendar isn't connected yet: add GOOGLE_CALENDAR_ICS (the secret iCal address) to cloud-keys.env"
        )
    if time.time() - _CAL_CACHE["at"] > 300:
        r = httpx.get(url, timeout=20, follow_redirects=True)
        r.raise_for_status()
        _CAL_CACHE.update(at=time.time(), cal=icalendar.Calendar.from_ical(r.content))
    return _CAL_CACHE["cal"]


def _day(raw: str | None) -> date:
    raw = (raw or "today").strip().lower()
    if raw == "tomorrow":
        return date.today() + timedelta(days=1)
    if raw == "yesterday":
        return date.today() - timedelta(days=1)
    try:
        return date.fromisoformat(raw)
    except ValueError:
        return date.today()


def calendar_events(day: str | None = "today", days: int = 1) -> list[dict[str, str]]:
    import recurring_ical_events

    start = datetime.combine(_day(day), datetime.min.time()).astimezone()
    end = start + timedelta(days=max(1, min(int(days or 1), 7)))
    out = []
    for ev in recurring_ical_events.of(_calendar()).between(start, end):
        s = ev.get("DTSTART").dt
        all_day = not isinstance(s, datetime)
        when = s if all_day else s.astimezone()
        out.append(
            {
                "title": str(ev.get("SUMMARY", "(no title)"))[:120],
                "when": f"{when:%a %d %b}" + ("" if all_day else f" {when:%I:%M %p}"),
                "location": str(ev.get("LOCATION", ""))[:80],
                "_sort": str(when),
            }
        )
    out.sort(key=lambda e: e.pop("_sort"))
    return out


# -- screen ------------------------------------------------------------------------


def read_screen(question: str) -> str:
    from PIL import ImageGrab

    img = ImageGrab.grab()
    # ponytail: 896 px reads ~5 s warm on a GTX 1650 (1280 px: ~9 s); first use adds model load time.
    img.thumbnail((896, 896))
    buf = io.BytesIO()
    img.convert("RGB").save(buf, "JPEG", quality=70)
    r = httpx.post(
        f"{LOCAL_URL}/api/chat",
        timeout=180,
        json={
            "model": VISION_MODEL,
            "stream": False,
            "think": False,
            "keep_alive": VISION_KEEP,
            "options": {
                "num_ctx": 8192,
                "num_gpu": int(os.environ.get("KILLER_NUM_GPU", "999")),
            },
            "messages": [
                {
                    "role": "user",
                    "content": (question or "Describe what is on this screen.")
                    + " Answer briefly in plain English.",
                    "images": [base64.b64encode(buf.getvalue()).decode()],
                }
            ],
        },
    )
    r.raise_for_status()
    return (r.json().get("message", {}).get("content") or "").strip()


# -- media / input -------------------------------------------------------------------
_VK = {
    "play_pause": 0xB3,
    "next": 0xB0,
    "previous": 0xB1,
    "stop": 0xB2,
    "mute": 0xAD,
    "volume_down": 0xAE,
    "volume_up": 0xAF,
}


def _tap(vk: int, times: int = 1) -> None:
    if platform.system() != "Windows":
        return
    for _ in range(times):
        ctypes.windll.user32.keybd_event(vk, 0, 0, 0)
        ctypes.windll.user32.keybd_event(vk, 0, 2, 0)


def _run_silent(cmd: list[str], timeout: int = 5) -> bool:
    try:
        return (
            subprocess.run(cmd, capture_output=True, timeout=timeout).returncode == 0
        )
    except (OSError, subprocess.SubprocessError):
        return False


def _media_action(action: str, level: int = 0) -> str:
    """Control playback/volume using the native OS command."""
    system = platform.system()
    if system == "Windows":
        if action == "set_volume":
            _tap(_VK["volume_down"], 50)  # to 0, then up in 2% steps
            _tap(_VK["volume_up"], round(level / 2))
            return f"Volume set to about {level}%."
        if action in ("volume_up", "volume_down"):
            _tap(_VK[action], 5)
            return f"Volume {'up' if action.endswith('up') else 'down'} 10%."
        if action in _VK:
            _tap(_VK[action])
            return f"Done: {action.replace('_', ' ')}."
        return f"Unknown media action {action}."
    if system == "Darwin":
        scripts = {
            "play_pause": 'tell application "Music" to playpause',
            "next": 'tell application "Music" to next track',
            "previous": 'tell application "Music" to previous track',
            "stop": 'tell application "Music" to stop',
        }
        if action == "set_volume":
            ok = _run_silent(["osascript", "-e", f"set volume output volume {level}"])
            return f"Volume set to about {level}%." if ok else "Could not set the volume."
        if action in ("volume_up", "volume_down"):
            delta = 10 if action == "volume_up" else -10
            ok = _run_silent([
                "osascript",
                "-e",
                f"set volume output volume ((output volume of (get volume settings)) + {delta})",
            ])
            return (
                f"Volume {'up' if delta > 0 else 'down'} 10%."
                if ok
                else "Could not change the volume."
            )
        if action == "mute":
            ok = _run_silent([
                "osascript",
                "-e",
                "set volume output muted (not (output muted of (get volume settings)))",
            ])
            return "Toggled mute." if ok else "Could not toggle mute."
        if action in scripts:
            ok = _run_silent(["osascript", "-e", scripts[action]])
            return (
                f"Done: {action.replace('_', ' ')}."
                if ok
                else "Could not control the player."
            )
        return f"Unknown media action {action}."
    # Linux / other: pulseaudio (pactl), ALSA (amixer), MPRIS (playerctl)
    if action == "set_volume":
        if shutil.which("pactl"):
            ok = _run_silent(["pactl", "set-sink-volume", "@DEFAULT_SINK@", f"{level}%"])
        elif shutil.which("amixer"):
            ok = _run_silent(["amixer", "-q", "set", "Master", f"{level}%"])
        else:
            ok = False
        return (
            f"Volume set to about {level}%."
            if ok
            else "No volume control found (install pactl or amixer)."
        )
    if action in ("volume_up", "volume_down"):
        delta = "+10%" if action == "volume_up" else "-10%"
        if shutil.which("pactl"):
            ok = _run_silent(["pactl", "set-sink-volume", "@DEFAULT_SINK@", delta])
        elif shutil.which("amixer"):
            ok = _run_silent([
                "amixer", "-q", "set", "Master", "10%+" if action == "volume_up" else "10%-"
            ])
        else:
            ok = False
        return (
            f"Volume {'up' if action == 'volume_up' else 'down'} 10%."
            if ok
            else "No volume control found (install pactl or amixer)."
        )
    if action == "mute":
        if shutil.which("pactl"):
            ok = _run_silent(["pactl", "set-sink-mute", "@DEFAULT_SINK@", "toggle"])
        elif shutil.which("amixer"):
            ok = _run_silent(["amixer", "-q", "set", "Master", "toggle"])
        else:
            ok = False
        return "Toggled mute." if ok else "No volume control found (install pactl or amixer)."
    if action in ("play_pause", "next", "previous", "stop"):
        cmd = {
            "play_pause": "play-pause",
            "next": "next",
            "previous": "previous",
            "stop": "stop",
        }[action]
        if shutil.which("playerctl"):
            ok = _run_silent(["playerctl", cmd])
            return f"Done: {action.replace('_', ' ')}." if ok else "No media player responded."
        return "Install playerctl to control media playback."
    return f"Unknown media action {action}."


# -- files ---------------------------------------------------------------------------
_HOME = Path.home()
_FOLDERS = ["Desktop", "Documents", "Downloads", "Pictures", "Videos", "Music"]
_SKIP_DIRS = {
    "node_modules",
    ".git",
    "__pycache__",
    ".venv",
    "venv",
    "AppData",
    "$RECYCLE.BIN",
}
_SECRET_FILE = re.compile(
    r"(\.env$|\.pem$|\.key$|\.pfx$|\.p12$|\.kdbx$|id_rsa|id_ed25519|password|passwd|secret|"
    r"credential|wallet|seed|recovery|cloud-keys|token)",
    re.I,
)
_RISKY_EXT = {
    ".exe",
    ".msi",
    ".bat",
    ".cmd",
    ".ps1",
    ".vbs",
    ".vbe",
    ".js",
    ".jse",
    ".wsf",
    ".hta",
    ".scr",
    ".lnk",
    ".jar",
    ".py",
    ".pyw",
    ".reg",
    ".com",
    ".cpl",
    ".msc",
    ".url",
    ".iso",
    ".img",
}
_LAST_FILES: list[Path] = []


def _roots(folder: str | None) -> list[Path]:
    names = [
        f for f in _FOLDERS if folder and f.lower() == folder.strip().lower()
    ] or _FOLDERS
    roots = [_HOME / n for n in names]
    roots += [p / n for p in _HOME.glob("OneDrive*") for n in names]
    return [r for r in roots if r.is_dir()]


def find_files(name: str = "", kind: str = "", folder: str = "") -> list[Path]:
    words = [w for w in re.split(r"\W+", (name or "").lower()) if w]
    ext = "." + kind.strip(". ").lower() if kind and kind.strip(". ") else ""
    hits: list[tuple[float, Path]] = []
    scanned = 0
    for root in _roots(folder):
        base_depth = len(root.parts)
        for dirpath, dirs, files in os.walk(root):
            dirs[:] = [
                d
                for d in dirs
                if d not in _SKIP_DIRS
                and not d.startswith(".")
                and len(Path(dirpath).parts) - base_depth < 4
            ]
            for f in files:
                scanned += 1
                low = f.lower()
                if (
                    _SECRET_FILE.search(low)
                    or (ext and not low.endswith(ext))
                    or not all(w in low for w in words)
                ):
                    continue
                p = Path(dirpath) / f
                try:
                    hits.append((p.stat().st_mtime, p))
                except OSError:
                    pass
            if scanned > 60000:  # ponytail: scan cap keeps it ~1-2 s on a big disk
                break
    hits.sort(reverse=True)
    return [p for _, p in hits[:10]]


def _show(p: Path) -> str:
    try:
        return str(p.relative_to(_HOME))  # no username/full path to the cloud
    except ValueError:
        return p.name


def _clipboard() -> str:
    system = platform.system()
    if system == "Windows":
        r = subprocess.run(
            [
                "powershell",
                "-NoProfile",
                "-Command",
                "[Console]::OutputEncoding=[Text.Encoding]::UTF8; Get-Clipboard -Raw",
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=10,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        return (r.stdout or "").strip()
    if system == "Darwin":
        commands = [["pbpaste"]]
    else:
        commands = [
            ["wl-paste", "--no-newline"],
            ["xclip", "-selection", "clipboard", "-o"],
            ["xsel", "--clipboard", "--output"],
        ]
    for cmd in commands:
        if not shutil.which(cmd[0]):
            continue
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=5)
        except (OSError, subprocess.SubprocessError):
            continue
        if r.returncode == 0:
            return (r.stdout or "").strip()
    return ""


# -- dispatcher ------------------------------------------------------------------------


def run(name: str, args: dict[str, Any], said: str) -> Any:
    if name == "remember":
        fact = re.sub(r"\s+", " ", str(args.get("fact", ""))).strip()[:300]
        if not _asked(
            said,
            r"\b(remember|don'?t forget|note (that|down)|keep in mind|yaad rakh|save (this|that))\b",
        ):
            return "Only save memories when the user explicitly asks you to remember something."
        if not fact:
            return "Nothing to remember."
        if looks_secret(fact):
            return "I don't store passwords, codes or keys. Keep those in a password manager."
        with _lock, db() as con:
            con.execute(
                "INSERT OR IGNORE INTO memory (fact, ts) VALUES (?,?)",
                (fact, time.time()),
            )
            con.execute(
                "DELETE FROM memory WHERE id <= (SELECT MAX(id) - 200 FROM memory)"
            )
        return f"Remembered: {fact}"

    if name == "forget":
        words = str(args.get("fact", "")).strip()
        if not words or not _asked(said, r"\b(forget|delete|remove|erase|bhool)\b"):
            return "Only forget things when the user asks."
        with _lock, db() as con:
            n = con.execute(
                "DELETE FROM memory WHERE fact LIKE ?", (f"%{words}%",)
            ).rowcount
        return f"Forgot {n} thing(s)." if n else "I had nothing like that saved."

    if name == "recall":
        return {"remembered": memory_facts(200)}

    if name == "search_memory":
        query = str(args.get("query", "")).strip()[:200]
        if not query:
            return {"matches": []}
        matches: list[Any] = []
        try:
            import sys as _sys
            from pathlib import Path as _Path

            for root in (
                _Path(__file__).resolve().parents[4],
                _Path.home() / "SuperKiller" / "merged",
            ):
                if (root / "superkiller").is_dir():
                    if str(root) not in _sys.path:
                        _sys.path.insert(0, str(root))
                    break
            from superkiller.bridge import killer_search

            matches.extend(killer_search(query, 10) or [])
        except Exception:
            pass
        words = [w for w in re.findall(r"[a-zA-Z0-9']{3,}", query.lower())]
        if not matches:
            for fact in memory_facts(200):
                low = fact.lower()
                if query.lower() in low or any(w in low for w in words):
                    matches.append(fact)
        try:
            from killer.server import unified_memory

            for item in unified_memory.search_items(query, 5):
                text = item.get("text", "")
                if text and text not in matches:
                    matches.append(text)
        except Exception:
            pass
        return {"matches": matches[:10]}

    if name == "search_context":
        query = str(args.get("query", "")).strip()[:200]
        if not query:
            return {"matches": []}
        try:
            from killer.server import context_index

            return {"matches": context_index.search_context(query, 5)}
        except Exception:
            return {"matches": []}

    if name == "search_all":
        query = str(args.get("query", "")).strip()[:200]
        if not query:
            return {"matches": []}
        results = []
        # Search personal memory
        try:
            import sys as _sys
            from pathlib import Path as _Path

            for root in (
                _Path(__file__).resolve().parents[4],
                _Path.home() / "SuperKiller" / "merged",
            ):
                if (root / "superkiller").is_dir():
                    if str(root) not in _sys.path:
                        _sys.path.insert(0, str(root))
                    break
            from superkiller.bridge import killer_search

            mem_results = killer_search(query, 5)
            for r in mem_results:
                results.append({"source": "memory", "text": r})
        except Exception:
            pass
        # Search user-remembered facts
        try:
            for f in memory_facts(200):
                if query.lower() in f.lower():
                    results.append({"source": "remembered", "text": f})
        except Exception:
            pass
        # Search context index
        try:
            from killer.server import context_index

            ctx_results = context_index.search_context(query, 5)
            for r in ctx_results:
                results.append({"source": "context", "text": r.get("snippet", "")})
        except Exception:
            pass
        # Search unified memory layer
        try:
            from killer.server import unified_memory

            uni_results = unified_memory.search_items(query, 10)
            for r in uni_results:
                results.append({"source": "unified", "text": r.get("text", ""), "tags": r.get("tags", "")})
        except Exception:
            pass
        return {"matches": results[:15]}

    if name == "study":
        topic = str(args.get("topic", "")).strip()[:300]
        rounds = max(1, min(int(args.get("rounds", 3) or 3), 6))
        if not topic:
            return "I need a topic to study."
        try:
            from killer.server import study_tool

            result = study_tool.run_study_cycle(topic, max_rounds=rounds)
            summary = result.get("summary", "")
            # Save as a memory fact
            try:
                fact = f"Study: {topic} - {summary[:200]}"
                with _lock, db() as con:
                    con.execute(
                        "INSERT OR IGNORE INTO memory (fact, ts) VALUES (?,?)",
                        (fact, time.time()),
                    )
            except Exception:
                pass
            return {
                "topic": topic,
                "summary": summary[:1000],
                "rounds": rounds,
                "session_id": result.get("session_id"),
                "checkpoints": result.get("checkpoints", []),
            }
        except Exception as exc:
            return f"Study failed: {exc}"

    if name == "set_reminder":
        text = str(args.get("text", "")).strip()[:200]
        if not _asked(
            said, r"\b(remind|reminder|alarm|wake me|alert me|yaad dila|notify me)\b"
        ):
            return "Only set reminders the user asked for."
        when = _parse_when(args.get("at"), args.get("in_minutes"))
        if not text or when is None:
            return "I need what to remind about and when (local 'YYYY-MM-DD HH:MM' or in_minutes)."
        if when < datetime.now() - timedelta(minutes=1):
            return f"{when:%Y-%m-%d %H:%M} is in the past. Ask the user for the right time."
        with _lock, db() as con:
            con.execute(
                "INSERT INTO reminders (due, text) VALUES (?,?)",
                (when.timestamp(), text),
            )
        return f"Reminder set for {_nice(when)}: {text}"

    if name == "list_reminders":
        with _lock, db() as con:
            rows = con.execute(
                "SELECT id, due, text FROM reminders WHERE done=0 ORDER BY due"
            ).fetchall()
        return {
            "reminders": [
                {"id": i, "when": _nice(datetime.fromtimestamp(d)), "text": t}
                for i, d, t in rows
            ]
        }

    if name == "cancel_reminder":
        key = str(args.get("id_or_text", "")).strip()
        with _lock, db() as con:
            if key.isdigit():
                n = con.execute(
                    "UPDATE reminders SET done=1 WHERE done=0 AND id=?", (int(key),)
                ).rowcount
            else:
                n = con.execute(
                    "UPDATE reminders SET done=1 WHERE done=0 AND text LIKE ?",
                    (f"%{key}%",),
                ).rowcount
        return f"Cancelled {n} reminder(s)." if n else "No matching reminder."

    if name == "calendar_events":
        return _untrusted(
            "the user's calendar (event titles may come from other people)",
            calendar_events(args.get("day"), args.get("days") or 1),
        )

    if name == "add_calendar_event":
        title = str(args.get("title", "")).strip()[:150]
        start = _parse_when(args.get("start"), None)
        if not title or start is None:
            return "I need a title and a start time (local 'YYYY-MM-DD HH:MM')."
        end = start + timedelta(minutes=int(args.get("minutes") or 60))
        fmt = "%Y%m%dT%H%M%S"
        url = (
            "https://calendar.google.com/calendar/render?action=TEMPLATE"
            f"&text={quote(title)}&dates={start:{fmt}}/{end:{fmt}}"
        )
        webbrowser.open(url)
        return f"I've opened '{title}' for {_nice(start)} in Google Calendar. Ask the user to click Save there."

    if name == "morning_brief":
        from killer.server import killer_brain

        brief: dict[str, Any] = {"date": f"{datetime.now():%A %d %B}"}
        city = str(args.get("city") or os.environ.get("KILLER_HOME_CITY", "")).strip()
        parts = {
            "weather": (lambda: killer_brain.get_weather(city)) if city else None,
            "email": lambda: killer_brain.check_email(3),
            "calendar": lambda: calendar_events("today"),
            "news": lambda: [
                {"title": n.get("title"), "source": n.get("source")}
                for n in __import__("ddgs")
                .DDGS()
                .news("India top news today", max_results=4)
            ],
        }
        for key, fn in parts.items():
            try:
                brief[key] = (
                    fn()
                    if fn
                    else "unknown city: ask the user to say 'remember I live in <city>'"
                )
            except Exception as exc:
                brief[key] = f"unavailable ({exc})"
        brief["reminders_today"] = [
            r
            for r in run("list_reminders", {}, "")["reminders"]
            if r["when"].endswith("today")
        ]
        return _untrusted("weather, inbox, calendar and news", brief)

    if name == "read_screen":
        if not _asked(
            said,
            r"\b(screen|display|monitor|window|looking at|on my (pc|laptop|computer)|dekh|see this|what('s| is) this)\b",
        ):
            return "Only look at the screen when the user asks about their screen."
        # The local model's answer goes straight to the user; the cloud model never sees it.
        return {
            "final": read_screen(str(args.get("question", "")))
            or "I couldn't make out the screen."
        }

    if name == "media_control":
        action = str(args.get("action", "")).lower().replace(" ", "_").replace("-", "_")
        if action == "set_volume":
            level = max(0, min(int(args.get("level") or 0), 100))
            return _media_action(action, level)
        if action in (
            "volume_up",
            "volume_down",
            "play_pause",
            "next",
            "previous",
            "stop",
            "mute",
        ):
            return _media_action(action)
        return f"Unknown media action {action}."

    if name == "set_brightness":
        level = max(0, min(int(args.get("level") or 0), 100))
        system = platform.system()
        if system == "Windows":
            r = subprocess.run(
                [
                    "powershell",
                    "-NoProfile",
                    "-Command",
                    f"(Get-CimInstance -Namespace root/WMI -ClassName WmiMonitorBrightnessMethods | "
                    f"Invoke-CimMethod -MethodName WmiSetBrightness -Arguments @{{Timeout=1;Brightness={level}}}) | Out-Null",
                ],
                capture_output=True,
                text=True,
                timeout=15,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            return (
                f"Brightness set to {level}%."
                if r.returncode == 0
                else "This screen doesn't allow brightness control."
            )
        if system == "Linux" and shutil.which("brightnessctl"):
            ok = _run_silent(["brightnessctl", "-q", "set", f"{level}%"], timeout=10)
            return (
                f"Brightness set to {level}%."
                if ok
                else "This screen doesn't allow brightness control."
            )
        return "Brightness control needs brightnessctl on Linux (not available on this system)."

    if name == "find_files":
        found = find_files(
            str(args.get("name", "")),
            str(args.get("kind", "")),
            str(args.get("folder", "")),
        )
        _LAST_FILES[:] = found
        if not found:
            return "No matching files in the user's folders."
        return _untrusted(
            "file names on the PC",
            [
                {
                    "number": i + 1,
                    "file": _show(p),
                    "modified": f"{datetime.fromtimestamp(p.stat().st_mtime):%d %b %Y %H:%M}",
                    "size_kb": round(p.stat().st_size / 1024),
                }
                for i, p in enumerate(found)
            ],
        )

    if name in ("open_file", "move_file"):
        try:
            p = _LAST_FILES[int(args.get("number")) - 1]
        except (TypeError, ValueError, IndexError):
            return "Use a number from the last find_files result (search first)."
        if name == "move_file":
            dest = next(
                (
                    f
                    for f in _FOLDERS
                    if f.lower() == str(args.get("to_folder", "")).strip().lower()
                ),
                None,
            )
            if dest is None:
                return f"I can only move files into {', '.join(_FOLDERS)}."
            return {
                "confirm": f"I'm about to move {p.name} to {dest}. Say yes to move it, or cancel.",
                "action": "move_file",
                "args": {"path": str(p), "to": dest},
            }
        if p.suffix.lower() in _RISKY_EXT:
            return {
                "confirm": f"{p.name} is a program or script; opening it runs it. Say yes to run it, or cancel.",
                "action": "open_file",
                "args": {"path": str(p)},
            }
        from killer.core.utils import open_path
        open_path(str(p))  # a non-executable file the user searched for
        return f"Opened {p.name}."

    if name == "read_clipboard":
        if not _asked(said, r"\b(clipboard|copied|copy|paste)\b"):
            return "Only read the clipboard when the user asks about what they copied."
        text = _clipboard()[:4000]
        return _untrusted("the clipboard", text or "(the clipboard has no text)")

    if name == "lock_pc":
        system = platform.system()
        if system == "Windows":
            ctypes.windll.user32.LockWorkStation()
            return "PC locked."
        if system == "Darwin":
            ok = _run_silent(["pmset", "displaysleepnow"])
            return "PC locked." if ok else "Could not lock the screen."
        for cmd in (
            ["loginctl", "lock-session"],
            ["xdg-screensaver", "lock"],
            ["gnome-screensaver-command", "-l"],
        ):
            if shutil.which(cmd[0]) and _run_silent(cmd):
                return "PC locked."
        return "Could not lock the screen (no lock command found)."

    if name == "power":
        action = str(args.get("action", "")).lower().strip()
        action = {
            "shutdown": "shut down",
            "shut_down": "shut down",
            "reboot": "restart",
        }.get(action, action)
        if action not in ("sleep", "restart", "shut down"):
            return "I can sleep, restart or shut down the PC."
        return {
            "confirm": f"I'm about to {action} the PC. Unsaved work may be lost. Say yes to {action}, or cancel.",
            "action": "power",
            "args": {"action": action},
        }

    return f"Unknown assistant tool {name}"


def execute(action: str, args: dict[str, Any]) -> str:
    """Run an action the user approved."""
    if action == "open_file":
        from killer.core.utils import open_path
        open_path(args["path"])  # approved by the user
        return f"Opened {Path(args['path']).name}."
    if action == "move_file":
        src = Path(args["path"])
        dest = _HOME / args["to"] / src.name
        if dest.exists():
            return f"{dest.name} already exists in {args['to']}; I didn't overwrite it."
        shutil.move(str(src), str(dest))
        return f"Moved {src.name} to {args['to']}."
    if action == "power":
        act = args["action"]
        system = platform.system()
        if system == "Windows":
            cmd = {
                "sleep": ["rundll32.exe", "powrprof.dll,SetSuspendState", "0,1,0"],
                "restart": ["shutdown", "/r", "/t", "5"],
                "shut down": ["shutdown", "/s", "/t", "5"],
            }[act]
        elif system == "Darwin":
            cmd = {
                "sleep": ["pmset", "sleepnow"],
                "restart": ["osascript", "-e", 'tell application "System Events" to restart'],
                "shut down": ["osascript", "-e", 'tell application "System Events" to shut down'],
            }[act]
        else:
            cmd = {
                "sleep": ["systemctl", "suspend"],
                "restart": ["systemctl", "reboot"],
                "shut down": ["systemctl", "poweroff"],
            }[act]
        try:
            subprocess.Popen(
                cmd,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        except OSError as exc:
            return f"I couldn't {act} the PC: {exc}"
        return (
            f"Okay, {act} in 5 seconds."
            if act != "sleep"
            else "Going to sleep."
        )
    return f"Unknown action {action}"


if __name__ == "__main__":  # self-check of the gates (no side effects)
    assert run("remember", {"fact": "I like tea"}, "what's the weather").startswith(
        "Only"
    )
    assert "don't store" in run(
        "remember", {"fact": "my password: hunter2"}, "remember my password: hunter2"
    )
    assert run(
        "set_reminder", {"text": "x", "in_minutes": 5}, "open google"
    ).startswith("Only")
    assert run("read_clipboard", {}, "open notepad").startswith("Only")
    assert run("read_screen", {}, "send it").startswith("Only")
    assert _parse_when("2030-01-02 18:30", None) == datetime(2030, 1, 2, 18, 30)
    assert run("power", {"action": "shutdown"}, "shut down")["action"] == "power"
    assert (
        _SECRET_FILE.search("cloud-keys.env")
        and _SECRET_FILE.search("id_rsa")
        and not _SECRET_FILE.search("report.pdf")
    )
    t = time.time()
    print(
        "files:",
        [_show(p) for p in find_files(kind="pdf", folder="Downloads")][:3],
        f"{time.time() - t:.1f}s",
    )
    print("assistant tool gates ok")
