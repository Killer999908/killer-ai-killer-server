#!/usr/bin/env bash
# killer-wrapper.sh — symlinked to ~/.local/bin/killer.
# Activates the managed venv and execs the real killer CLI.

OPENJARVIS_HOME="${OPENJARVIS_HOME:-$HOME/.openjarvis}"
VENV="$OPENJARVIS_HOME/.venv"

if [[ ! -d "$VENV" ]]; then
    echo "killer: venv not found at $VENV" >&2
    echo "Re-run the installer: curl -fsSL https://codeWithNitish01.github.io/OpenKiller/install.sh | bash" >&2
    exit 1
fi

exec "$VENV/bin/killer" "$@"
