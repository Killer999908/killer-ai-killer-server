#!/usr/bin/env python3
import os, sys

base = os.path.dirname(os.path.abspath(__file__))

# Load API keys / tokens from ~/.openjarvis/cloud-keys.env first, so values
# in the env file (e.g. OMNIROUTE_LOCAL_FALLBACK) win over defaults.
env_path = os.path.join(os.path.expanduser("~"), ".openjarvis", "cloud-keys.env")
if os.path.exists(env_path):
    with open(env_path) as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                v = v.strip()
                if len(v) >= 2 and v[0] == v[-1] and v[0] in "\"'":
                    v = v[1:-1]
                os.environ.setdefault(k.strip(), v)

os.environ.setdefault("OMNIROUTE_URL", "http://127.0.0.1:20128")
os.environ.setdefault("CLOUD_MODEL", "killer-free")
os.environ.setdefault("OLLAMA_HOST", "http://localhost:11434")
os.environ.setdefault("OMNIROUTE_LOCAL_FALLBACK", "sorc/qwen3.5-instruct-uncensored:2b")
os.environ.setdefault("HEAVY_LOCAL_MODEL", "tripolskypetr/qwen3.5-uncensored-aggressive:4b")

venv_killer = os.path.join(base, ".venv", "bin", "killer")
if os.path.exists(venv_killer):
    args = [venv_killer, "serve", "--host", "127.0.0.1", "--port", "8001"]
else:
    args = [sys.executable, "-m", "killer", "serve", "--host", "127.0.0.1", "--port", "8001"]

os.chdir(base)
os.execvp(args[0], args)
