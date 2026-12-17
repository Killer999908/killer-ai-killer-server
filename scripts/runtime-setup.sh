#!/usr/bin/env bash
# Link the home runtime path to this checkout's .openclaw folder and lock
# down file permissions. Safe to run more than once.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RUNTIME="$ROOT/.openclaw"
LINK="$HOME/.openclaw"

if [ ! -d "$RUNTIME" ]; then
    echo "Runtime folder not found at $RUNTIME" >&2
    exit 1
fi

chmod 700 "$RUNTIME"

TARGET="$(readlink -f "$RUNTIME")"
if [ -L "$LINK" ] && [ "$(readlink -f "$LINK")" = "$TARGET" ]; then
    echo "Runtime link is already correct: $LINK -> $RUNTIME"
elif [ -e "$LINK" ]; then
    BACKUP="$LINK.bak-$(date +%Y%m%d-%H%M%S)"
    mv "$LINK" "$BACKUP"
    ln -sfn "$RUNTIME" "$LINK"
    echo "Moved old $LINK to $BACKUP"
    echo "Linked $LINK -> $RUNTIME"
else
    ln -sfn "$RUNTIME" "$LINK"
    echo "Linked $LINK -> $RUNTIME"
fi

[ -f "$RUNTIME/ui_token" ] && chmod 600 "$RUNTIME/ui_token"
[ -f "$RUNTIME/.env.enc" ] && chmod 600 "$RUNTIME/.env.enc"
[ -f "$HOME/.config/killer/vault.key" ] && chmod 600 "$HOME/.config/killer/vault.key"
echo "Runtime permissions are set."
