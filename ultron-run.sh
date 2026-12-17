#!/usr/bin/env bash
export PATH="$HOME/.local/bin:$PATH"
cd ~/OpenKiller || { echo "OpenKiller folder missing"; exit 1; }
API=8010; UI=5173

echo "[1/6] stopping old Killer/HUD processes"
pkill -f "killer gui" 2>/dev/null; pkill -f "killer serve" 2>/dev/null
pkill -f "vite --host 127.0.0.1 --port $UI" 2>/dev/null
sleep 2
for p in $API $UI; do ss -ltn | grep -q ":$p " && { echo "port $p still in use:"; sudo ss -ltnp | grep ":$p "; exit 1; }; done

echo "[2/6] config"
sed -i 's/^default = "openrouter"/default = "omniroute"/' ~/.openjarvis/config.toml
sed -i 's/^OMNIROUTE_LOCAL_FALLBACK=.*/OMNIROUTE_LOCAL_FALLBACK=llama3.2:1b/' ~/.openjarvis/cloud-keys.env
set -a; . ~/.openjarvis/cloud-keys.env; set +a
export OMNIROUTE_URL=http://127.0.0.1:4000
export CLOUD_MODEL=killer-deep

echo "[3/6] omniroute"
if ! curl -s -m5 -o /dev/null http://127.0.0.1:20128/; then
  OMNIROUTE_SERVER_HOST=127.0.0.1 nohup omniroute --no-open > ~/omniroute.log 2>&1 &
  sleep 12
fi
curl -s -m5 -o /dev/null http://127.0.0.1:20128/ && echo "omniroute OK" || { echo "omniroute FAILED"; tail -15 ~/omniroute.log; exit 1; }

echo "[4/6] backend on $API"
nohup .venv/bin/killer serve --host 127.0.0.1 --port $API > ~/killer-server.log 2>&1 &
for i in $(seq 1 40); do curl -sf -m3 http://127.0.0.1:$API/health >/dev/null && break; sleep 2; done
curl -s -m5 -w "  [HTTP %{http_code}]\n" http://127.0.0.1:$API/health
curl -sf -m5 http://127.0.0.1:$API/health >/dev/null || { echo "BACKEND FAILED. Log:"; tail -30 ~/killer-server.log; exit 1; }

echo "[5/6] model test"
timeout 90 .venv/bin/killer ask "Say hi in five words" 2>&1 | tail -6

echo "[6/6] starting HUD  ->  open http://127.0.0.1:$UI/killer   (Ctrl+C stops the HUD; backend keeps running)"
.venv/bin/killer gui --no-server --api-port $API
