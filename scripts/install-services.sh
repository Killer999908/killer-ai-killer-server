#!/usr/bin/env bash
# Install and start the Killer user-level systemd services.
# Replaces the old tmux + keepalive session loop.
set -euo pipefail

ROOT="${KILLER_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
PYTHON="${KILLER_PYTHON:-/usr/bin/python3}"
VENV_PY="$ROOT/.openclaw/voice-venv/bin/python3"
UNIT_SRC="$ROOT/deploy/systemd/user"
UNIT_DST="$HOME/.config/systemd/user"
UNITS=(
    killer-brain.service
    killer-core.service
    killer-ui.service
    killer-autopilot.service
    killer-monitor.service
    killer-voice.service
    killer-tunnel.service
    killer-logrotate.timer
)

if ! command -v systemctl >/dev/null 2>&1; then
    echo "systemctl not found; cannot install user services" >&2
    exit 1
fi
if [ ! -x "$PYTHON" ]; then
    echo "Python not found at $PYTHON (set KILLER_PYTHON)" >&2
    exit 1
fi
if [ ! -x "$VENV_PY" ]; then
    echo "Voice venv Python not found at $VENV_PY" >&2
    exit 1
fi
for unit in "${UNITS[@]}"; do
    src="$UNIT_SRC/$unit"
    [ -f "$src" ] || [ -f "$UNIT_SRC/killer-logrotate.service" ] || true
done
if [ ! -f "$UNIT_SRC/killer-brain.service" ]; then
    echo "Unit templates missing under $UNIT_SRC" >&2
    exit 1
fi

STOP_TMUX=1
if [ "${1:-}" = "--keep-tmux" ]; then
    STOP_TMUX=0
fi

if [ "$STOP_TMUX" = 1 ]; then
    echo "Stopping old tmux sessions and keepalive..."
    for s in killer-brain killer-core killer-ui killer-voice killer-autopilot \
             killer-monitor killer-tunnel killer-keepalive; do
        tmux kill-session -t "$s" 2>/dev/null || true
    done
    pkill -f 'bin/killer-keepalive' 2>/dev/null || true
fi
rm -f "$ROOT/.openclaw/PAUSED"

mkdir -p "$UNIT_DST"
"$PYTHON" - "$UNIT_SRC" "$UNIT_DST" "$ROOT" "$HOME" "$PYTHON" "$VENV_PY" <<'PYEOF'
import sys
from pathlib import Path

src = Path(sys.argv[1])
dst = Path(sys.argv[2])
root, home, python, venv_python = sys.argv[3], sys.argv[4], sys.argv[5], sys.argv[6]
pairs = [
    ("@ROOT@", root),
    ("@HOME@", home),
    ("@PYTHON@", python),
    ("@VENV_PYTHON@", venv_python),
]
names = [
    "killer-brain.service",
    "killer-core.service",
    "killer-ui.service",
    "killer-autopilot.service",
    "killer-monitor.service",
    "killer-voice.service",
    "killer-tunnel.service",
    "killer-logrotate.service",
    "killer-logrotate.timer",
]
for name in names:
    text = (src / name).read_text(encoding="utf-8")
    for old, new in pairs:
        text = text.replace(old, new)
    out = dst / name
    out.write_text(text, encoding="utf-8")
    print(f"installed {out}")
PYEOF

# Retire the old per-minute tmux respawner from the user crontab.
if command -v crontab >/dev/null 2>&1 && crontab -l >/dev/null 2>&1; then
    "$PYTHON" - "$ROOT" "$HOME" <<'PYEOF'
import subprocess
import sys
from pathlib import Path

root, home = sys.argv[1], sys.argv[2]
cur = subprocess.check_output(["crontab", "-l"], text=True)
lines = cur.splitlines()
out, changed = [], False
for line in lines:
    if "tmux has-session -t killer-" in line or "killer-keepalive" in line:
        changed = True
        continue
    if line.startswith("@reboot") and "killer-start" in line:
        out.append('@reboot export PATH=%s/bin:$PATH && sleep 30 && "%s/killer-start" >/dev/null 2>&1'
                   % (home, root))
        changed = True
        continue
    out.append(line)
if changed:
    backup = Path(root) / ".openclaw" / "tmp" / "crontab.before-systemd.bak"
    backup.parent.mkdir(parents=True, exist_ok=True)
    backup.write_text(cur, encoding="utf-8")
    subprocess.run(["crontab", "-"], input="\n".join(out).strip() + "\n",
                   text=True, check=True)
    print("Removed old tmux/keepalive cron lines (backup: %s)" % backup)
PYEOF
fi

systemctl --user daemon-reload
systemctl --user enable --now "${UNITS[@]}"

if command -v loginctl >/dev/null 2>&1; then
    loginctl enable-linger "$USER" 2>/dev/null || \
        echo "Note: could not enable linger for $USER (services start at login)."
fi

# Wait for the main ports to come up.
for _ in $(seq 1 20); do
    if (echo >/dev/tcp/127.0.0.1/4000) 2>/dev/null && \
       (echo >/dev/tcp/127.0.0.1/18789) 2>/dev/null; then
        break
    fi
    sleep 0.5
done

echo
echo "=== Killer user services ==="
for unit in "${UNITS[@]}"; do
    printf '%-28s %s\n' "$unit" "$(systemctl --user is-active "$unit" 2>/dev/null || true)"
done
