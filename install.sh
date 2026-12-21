#!/usr/bin/env bash
# =============================================================
#  KILLER install.sh — legacy offline pentest engine only.
#  This does NOT install the Killer AI assistant server (see README).
#  Target: Kali Linux on a 4 GB RAM laptop
# =============================================================
set -euo pipefail

GREEN='\033[0;32m'; YELLOW='\033[1;33m'; NC='\033[0m'
info()  { echo -e "${GREEN}[*]${NC} $1"; }
warn()  { echo -e "${YELLOW}[!]${NC} $1"; }

# ---------- 1. core pentest tools (most already ship with Kali) ----------
info "Installing / verifying pentest tools..."
sudo apt-get update -y
sudo apt-get install -y --no-install-recommends \
    nmap nikto whatweb gobuster ffuf sqlmap dirb \
    whois dnsutils curl traceroute netcat-openbsd \
    python3-pip python3-venv espeak-ng piper aplay

# ---------- 2. offline voice (speech-to-text) ----------
info "Installing offline speech recognition (Vosk)..."
python3 -m pip install --break-system-packages --user vosk pyaudio 2>/dev/null \
  || python3 -m pip install --user vosk pyaudio

STT_DIR="${HOME}/.killer/models/vosk"
if [ ! -d "$STT_DIR" ]; then
    info "Downloading Vosk small English model (~40 MB)..."
    mkdir -p "$STT_DIR"
    cd /tmp
    curl -sSL -o vosk-model.zip \
      https://alphacephei.com/vosk/models/vosk-model-small-en-us-0.15.zip
    unzip -q vosk-model.zip
    mv vosk-model-small-en-us-0.15/* "$STT_DIR/"
    rm -rf vosk-model.zip vosk-model-small-en-us-0.15
fi

# ---------- 3. local LLM brain (Ollama, fully offline after download) ----------
if ! command -v ollama >/dev/null 2>&1; then
    warn "Ollama is not installed. Install it from your package manager or https://ollama.com/download"
    warn "Skipped automatic install: piping a remote script into a shell is unsafe."
fi
info "Pulling qwen2.5:3b (4-bit ~2 GB RAM, fits 4 GB laptops)..."
ollama pull qwen2.5:3b || warn "Ollama model pull failed — run 'ollama pull qwen2.5:3b' later"

# ---------- 4. 4 GB RAM tuning (zram swap so scans don't OOM) ----------
info "Enabling zram swap for low-RAM safety..."
if ! lsmod | grep -q zram; then
    sudo modprobe zram 2>/dev/null || true
fi
if ! grep -q zram /proc/swaps 2>/dev/null; then
    sudo sh -c 'echo 512M > /sys/block/zram0/disksize 2>/dev/null || true'
    sudo swapon /dev/zram0 2>/dev/null || true
fi
warn "TIP: if scans are slow, add swapfile: sudo fallocate -l 4G /swapfile && sudo mkswap /swapfile && sudo swapon /swapfile"

# ---------- 5. start the LLM service ----------
if command -v ollama >/dev/null 2>&1; then
    info "Starting Ollama service..."
    (nohup ollama serve >/dev/null 2>&1 &) || true
    sleep 2
fi

# ---------- 6. plugin data dirs ----------
mkdir -p "$(dirname "$0")/data"

info "Done!"
cat <<EOF

KILLER is ready. Start it with:

    cd $(cd "$(dirname "$0")" && pwd)
    python3 scripts/legacy/killer.py --self-test
    python3 scripts/legacy/killer.py # text mode
    python3 scripts/legacy/killer.py --voice # voice mode (needs a microphone)

Declare your authorized scope on first run:  scope 10.10.10.0/24
EOF
