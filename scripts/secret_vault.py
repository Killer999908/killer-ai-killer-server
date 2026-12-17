#!/usr/bin/env python3
"""Encrypted secret vault for Killer.

The vault stores API keys and tokens in ``.openclaw/.env.enc``. It is
encrypted with AES-256-GCM using a random key kept outside the project at
``~/.config/killer/vault.key`` (mode 600). The plain-text ``.env`` file is
no longer needed.

Usage:
    python3 scripts/secret_vault.py init
    python3 scripts/secret_vault.py encrypt [--keep-plain]
    python3 scripts/secret_vault.py keys
    python3 scripts/secret_vault.py export          # shell export lines
    python3 scripts/secret_vault.py run -- CMD...   # run CMD with secrets
    python3 scripts/secret_vault.py set KEY VALUE

Environment overrides:
    KILLER_VAULT_FILE   path to the encrypted vault
    KILLER_VAULT_KEY    path to the master key
"""

from __future__ import annotations

import base64
import json
import os
import stat
import subprocess
import sys
from pathlib import Path

from cryptography.hazmat.primitives.ciphers.aead import AESGCM

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_VAULT = REPO_ROOT / ".openclaw" / ".env.enc"
DEFAULT_PLAIN = REPO_ROOT / ".openclaw" / ".env"
DEFAULT_KEY = Path.home() / ".config" / "killer" / "vault.key"


def vault_path() -> Path:
    return Path(os.environ.get("KILLER_VAULT_FILE", str(DEFAULT_VAULT)))


def key_path() -> Path:
    return Path(os.environ.get("KILLER_VAULT_KEY", str(DEFAULT_KEY)))


def _read_key() -> bytes:
    path = key_path()
    if not path.exists():
        raise SystemExit(
            f"Vault key not found at {path}. Run: python3 scripts/secret_vault.py init"
        )
    key = path.read_bytes()
    if len(key) != 32:
        raise SystemExit(f"Vault key at {path} is not 32 bytes")
    return key


def _ensure_key() -> bytes:
    path = key_path()
    if path.exists():
        return _read_key()
    path.parent.mkdir(parents=True, exist_ok=True)
    os.chmod(path.parent, 0o700)
    key = os.urandom(32)
    path.write_bytes(key)
    os.chmod(path, 0o600)
    return key


def _encrypt(secrets: dict[str, str], key: bytes) -> str:
    nonce = os.urandom(12)
    plain = json.dumps({"v": 1, "secrets": secrets}).encode("utf-8")
    ct = AESGCM(key).encrypt(nonce, plain, b"killer-vault-v1")
    return json.dumps({
        "v": 1,
        "nonce": base64.b64encode(nonce).decode("ascii"),
        "ciphertext": base64.b64encode(ct).decode("ascii"),
    })


def _decrypt(blob: str, key: bytes) -> dict[str, str]:
    data = json.loads(blob)
    nonce = base64.b64decode(data["nonce"])
    ct = base64.b64decode(data["ciphertext"])
    plain = AESGCM(key).decrypt(nonce, ct, b"killer-vault-v1")
    payload = json.loads(plain.decode("utf-8"))
    secrets = payload.get("secrets")
    if not isinstance(secrets, dict):
        raise SystemExit("Vault payload is malformed")
    return {str(k): str(v) for k, v in secrets.items()}


def load_vault() -> dict[str, str]:
    path = vault_path()
    if not path.exists():
        return {}
    return _decrypt(path.read_text(encoding="utf-8"), _read_key())


def save_vault(secrets: dict[str, str]) -> None:
    path = vault_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    blob = _encrypt(secrets, _ensure_key())
    tmp = path.with_suffix(".tmp")
    tmp.write_text(blob, encoding="utf-8")
    os.chmod(tmp, 0o600)
    tmp.replace(path)
    os.chmod(path, 0o600)


def parse_env_file(path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    for raw in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.strip()
        if k:
            out[k] = v.strip().strip('"').strip("'")
    return out


def cmd_init(_args: list[str]) -> int:
    _ensure_key()
    print(f"Vault key ready at {key_path()} (mode 600)")
    return 0


def cmd_encrypt(args: list[str]) -> int:
    keep_plain = "--keep-plain" in args
    src = DEFAULT_PLAIN
    if not src.exists():
        if vault_path().exists():
            print("Vault already exists and no plain .env was found.")
            return 0
        raise SystemExit(f"No plain env file at {src}")
    secrets = parse_env_file(src)
    if not secrets:
        raise SystemExit("Plain env file has no KEY=VALUE lines")
    key = _ensure_key()
    blob = _encrypt(secrets, key)
    # Verify a round trip before replacing anything.
    if _decrypt(blob, key) != secrets:
        raise SystemExit("Vault round-trip check failed; plain file kept")
    path = vault_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(blob, encoding="utf-8")
    os.chmod(tmp, 0o600)
    tmp.replace(path)
    os.chmod(path, 0o600)
    if not keep_plain:
        src.unlink()
    print(f"Encrypted {len(secrets)} secret(s) to {path} (mode 600)")
    if not keep_plain:
        print(f"Removed plain file {src}")
    return 0


def cmd_keys(_args: list[str]) -> int:
    for name in sorted(load_vault()):
        print(name)
    return 0


def cmd_export(_args: list[str]) -> int:
    import shlex

    for name, value in load_vault().items():
        if not name.replace("_", "").isalnum():
            continue
        print(f"export {name}={shlex.quote(value)}")
    return 0


def cmd_run(args: list[str]) -> int:
    if args and args[0] == "--":
        args = args[1:]
    if not args:
        print("Usage: secret_vault.py run -- CMD...", file=sys.stderr)
        return 2
    env = dict(os.environ)
    for name, value in load_vault().items():
        env.setdefault(name, value)
    return subprocess.call(args, env=env)


def cmd_set(args: list[str]) -> int:
    if len(args) != 2:
        print("Usage: secret_vault.py set KEY VALUE", file=sys.stderr)
        return 2
    secrets = load_vault()
    secrets[args[0]] = args[1]
    save_vault(secrets)
    print(f"Set {args[0]} in {vault_path()}")
    return 0


def main(argv: list[str]) -> int:
    if len(argv) < 2 or argv[1] in ("-h", "--help"):
        print(__doc__)
        return 0
    cmd, rest = argv[1], argv[2:]
    handlers = {
        "init": cmd_init,
        "encrypt": cmd_encrypt,
        "keys": cmd_keys,
        "export": cmd_export,
        "run": cmd_run,
        "set": cmd_set,
    }
    fn = handlers.get(cmd)
    if fn is None:
        print(f"Unknown command: {cmd}", file=sys.stderr)
        return 2
    return fn(rest)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
