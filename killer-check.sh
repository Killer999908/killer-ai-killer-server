#!/usr/bin/env bash
export PATH="$HOME/.local/bin:$PATH"
OUT=~/killer-report.txt
redact() { sed -E 's/(AQ\.[A-Za-z0-9_-]{4})[A-Za-z0-9_-]+/\1****/g; s/(sk-or-v1-[a-z0-9]{4})[a-z0-9]+/\1****/g; s/(gsk_[A-Za-z0-9]{4})[A-Za-z0-9]+/\1****/g; s/(VENICE_INFERENCE_KEY_[A-Za-z0-9]{4})[A-Za-z0-9_-]+/\1****/g; s/(nvapi-[A-Za-z0-9]{4})[A-Za-z0-9_-]+/\1****/g; s/(KEY|TOKEN|PASSWORD)=.{6,}/\1=****/g'; }
sec() { echo; echo "=== $1 ==="; }
ok()  { echo "[OK]   $1"; }
bad() { echo "[FAIL] $1"; }
{
echo "KILLER REPORT  $(date)"
sec "SYSTEM"
uname -sr; python3 --version; node -v; npm -v; uv --version 2>&1
command -v ollama >/dev/null && ok "ollama installed ($(ollama --version 2>&1 | tail -1))" || bad "ollama not installed (optional)"

sec "FILES"
cd ~/OpenKiller 2>/dev/null && ok "repo ~/OpenKiller" || bad "repo missing"
[ -x .venv/bin/killer ] && ok "killer CLI: $(.venv/bin/killer --version 2>&1)" || bad "killer CLI missing (.venv)"
[ -d frontend/node_modules ] && ok "frontend node_modules" || bad "frontend not installed"
[ -d frontend/dist ] && ok "frontend built (dist)" || echo "[INFO] frontend/dist not found"
command -v omniroute >/dev/null && ok "omniroute installed" || bad "omniroute not installed"
[ -f ~/.openjarvis/cloud-keys.env ] && { ok "cloud-keys.env present, key names set:"; grep -oE '^[A-Z_]+=.+' ~/.openjarvis/cloud-keys.env | cut -d= -f1 | tr '\n' ' '; echo; ls -l ~/.openjarvis/cloud-keys.env | cut -c1-10; } || bad "cloud-keys.env missing"
[ -f ~/.openjarvis/config.toml ] && { ok "config.toml:"; cat ~/.openjarvis/config.toml; } || bad "config.toml missing"
grep -q STORAGE_ENCRYPTION_KEY ~/.omniroute/.env 2>/dev/null && ok "omniroute storage key set" || bad "omniroute storage key missing"

sec "PORTS / PROCESSES"
for p in 8000 20128 11434; do (ss -ltn 2>/dev/null | grep -q ":$p ") && ok "port $p listening" || bad "port $p not listening"; done
pgrep -af "omniroute" | head -2 | cut -c1-120
pgrep -af "killer serve" | head -2 | cut -c1-120

sec "KILLER SERVER"
curl -s -m 5 http://127.0.0.1:8000/health && echo || bad "no /health response"
curl -s -m 5 -o /dev/null -w "HUD /killer HTTP %{http_code}\n" http://127.0.0.1:8000/killer

sec "OMNIROUTE"
omniroute providers list 2>&1 | head -25
omniroute combo list 2>&1 | head -15
omniroute health 2>&1 | head -15

sec "LIVE MODEL TEST (via OmniRoute combo killer-free)"
curl -s -m 60 http://127.0.0.1:20128/v1/chat/completions -H "Content-Type: application/json" \
 -d '{"model":"killer-free","messages":[{"role":"user","content":"Say hi in five words"}]}' | head -c 700; echo
sec "KILLER ASK TEST"
timeout 90 .venv/bin/killer ask "Say hi in five words" 2>&1 | tail -8

sec "KILLER DOCTOR"
timeout 90 .venv/bin/killer doctor 2>&1 | tail -30

sec "OLLAMA"
curl -s -m 5 http://127.0.0.1:11434/api/tags | head -c 400; echo

sec "AUDIO / MIC"
(arecord -l 2>&1 | head -6) || echo "arecord not available"

sec "LOG TAILS"
echo "--- killer-server.log"; tail -15 ~/killer-server.log 2>&1
echo "--- omniroute.log";     tail -15 ~/omniroute.log 2>&1
} 2>&1 | redact | tee "$OUT"
echo; echo "Saved to $OUT. Copy everything above and paste it to Claude."
