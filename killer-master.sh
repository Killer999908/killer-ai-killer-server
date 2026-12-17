#!/usr/bin/env bash
set -u
export PATH="$HOME/.local/bin:$PATH"
cd ~/OpenKiller || { echo "OpenKiller folder not found in ~"; exit 1; }

echo "== 1/7 npm config =="
npm config delete allow-scripts --location=user 2>/dev/null
sed -i '/allow-scripts/d' ~/.npmrc 2>/dev/null

echo "== 2/7 python deps =="
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
uv sync --python 3.11 --extra desktop --extra voice --extra killer-desktop --extra browser || exit 1

echo "== 3/7 frontend =="
(cd frontend && npx -y npm@11.19.0 install && (npx -y npm@11.19.0 run build || true)) || echo "frontend failed, continuing"

echo "== 4/7 omniroute =="
command -v omniroute >/dev/null || sudo npm install -g --allow-scripts=omniroute,keytar,onnxruntime-node,@parcel/watcher,@swc/core,protobufjs,esbuild omniroute

echo "== 5/7 keys + config =="
mkdir -p ~/.openjarvis ~/.omniroute
[ -f ~/.openjarvis/cloud-keys.env ] || { echo "~/.openjarvis/cloud-keys.env missing"; exit 1; }
grep -q STORAGE_ENCRYPTION_KEY ~/.omniroute/.env 2>/dev/null || echo "STORAGE_ENCRYPTION_KEY=$(openssl rand -hex 32)" >> ~/.omniroute/.env
[ -f ~/.openjarvis/config.toml ] || printf '[intelligence]\ndefault_model = "killer-free"\n' > ~/.openjarvis/config.toml
set -a; . ~/.openjarvis/cloud-keys.env; set +a

echo "== 6/7 start omniroute + add providers + combo =="
pkill -f omniroute 2>/dev/null; sleep 1
OMNIROUTE_SERVER_HOST=127.0.0.1 nohup omniroute --no-open > ~/omniroute.log 2>&1 &
sleep 12
omniroute providers add gemini     --credential-env GEMINI_API_KEY     --yes
omniroute providers add groq       --credential-env GROQ_API_KEY       --yes
omniroute providers add openrouter --credential-env OPENROUTER_API_KEY --yes
omniroute providers add venice     --credential-env VENICE_API_KEY     --yes
omniroute combo create killer-free --strategy priority --models "gemini/gemini-3.8-flash,groq/openai/gpt-oss-120b"
omniroute providers list
omniroute combo list

echo "== 7/7 start killer =="
pkill -f "killer serve" 2>/dev/null
nohup .venv/bin/killer serve --host 127.0.0.1 --port 8000 > ~/killer-server.log 2>&1 &
sleep 6
.venv/bin/killer doctor 2>&1 | tail -20
echo "HUD: http://127.0.0.1:8000/killer   OmniRoute: http://127.0.0.1:20128"
