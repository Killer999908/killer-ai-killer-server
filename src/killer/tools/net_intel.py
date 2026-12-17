"""Network diagnostics tools — DNS, SSL/TLS cert inspection, TCP port check, HTTP trace, IP."""

from __future__ import annotations

import json
import socket
import ssl
import time
from typing import Any, Dict, List

import httpx
import psutil

from killer.core.registry import ToolRegistry
from killer.core.types import ToolResult
from killer.tools._stubs import BaseTool, ToolSpec


def _ok(tool_name: str, data: Any) -> ToolResult:
    content = data if isinstance(data, str) else json.dumps(data, indent=2, default=str)
    return ToolResult(tool_name=tool_name, content=content, success=True)


def _err(tool_name: str, message: str) -> ToolResult:
    return ToolResult(tool_name=tool_name, content=message, success=False)


@ToolRegistry.register("net_diag")
class NetDiagTool(BaseTool):
    """Run network diagnostics: DNS lookup, TCP port check, SSL cert, HTTP headers, or IP."""

    tool_id = "net_diag"

    @property
    def spec(self) -> ToolSpec:
        return ToolSpec(
            name="net_diag",
            description=(
                "Network diagnostics: DNS resolution ('dns'), TCP port check ('port'), "
                "SSL/TLS certificate inspection ('ssl'), HTTP header/redirect trace ('headers'), "
                "or local/public IP info ('ip')."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["dns", "port", "ssl", "headers", "ip"],
                        "description": "Diagnostic operation.",
                    },
                    "target": {
                        "type": "string",
                        "description": "Hostname, IP, or URL (required except for 'ip').",
                    },
                    "port": {
                        "type": "integer",
                        "description": "TCP port (for 'port' or 'ssl', default 443).",
                        "default": 443,
                    },
                    "timeout": {
                        "type": "number",
                        "description": "Timeout in seconds (default 5.0).",
                        "default": 5.0,
                    },
                },
                "required": ["action"],
            },
            category="network",
        )

    def execute(self, **params: Any) -> ToolResult:
        action = params.get("action", "dns")
        target = str(params.get("target", "")).strip()
        port = int(params.get("port", 443))
        timeout = max(0.5, min(float(params.get("timeout", 5.0)), 30.0))

        if action == "ip":
            ifaces: Dict[str, List[str]] = {}
            for name, addrs in psutil.net_if_addrs().items():
                v4 = [a.address for a in addrs if a.family == socket.AF_INET]
                if v4:
                    ifaces[name] = v4
            public_ip = None
            try:
                with httpx.Client(timeout=timeout) as client:
                    public_ip = client.get("https://api.ipify.org").text.strip()
            except Exception:
                pass
            return _ok("net_diag", {"local_interfaces": ifaces, "public_ip": public_ip})

        if not target:
            return _err("net_diag", f"'target' is required for action '{action}'.")

        if action == "dns":
            try:
                infos = socket.getaddrinfo(target, None)
                ips = sorted({item[4][0] for item in infos})
                return _ok("net_diag", {"host": target, "addresses": ips})
            except Exception as exc:
                return _err("net_diag", f"DNS lookup failed: {exc}")

        if action == "port":
            t0 = time.perf_counter()
            try:
                with socket.create_connection((target, port), timeout=timeout):
                    ms = round((time.perf_counter() - t0) * 1000, 2)
                return _ok(
                    "net_diag",
                    {"host": target, "port": port, "open": True, "latency_ms": ms},
                )
            except Exception as exc:
                return _ok(
                    "net_diag",
                    {"host": target, "port": port, "open": False, "error": str(exc)},
                )

        if action == "ssl":
            ctx = ssl.create_default_context()
            try:
                with socket.create_connection((target, port), timeout=timeout) as sock:
                    with ctx.wrap_socket(sock, server_hostname=target) as ssock:
                        cert = ssock.getpeercert()
                        return _ok(
                            "net_diag",
                            {
                                "host": target,
                                "port": port,
                                "protocol": ssock.version(),
                                "subject": dict(x[0] for x in cert.get("subject", ())),
                                "issuer": dict(x[0] for x in cert.get("issuer", ())),
                                "not_before": cert.get("notBefore"),
                                "not_after": cert.get("notAfter"),
                            },
                        )
            except Exception as exc:
                return _err("net_diag", f"SSL inspection failed: {exc}")

        if action == "headers":
            url = target if target.startswith(("http://", "https://")) else f"https://{target}"
            try:
                with httpx.Client(follow_redirects=True, timeout=timeout) as client:
                    resp = client.head(url)
                chain = [
                    {"status": h.status_code, "url": str(h.url)} for h in resp.history
                ]
                return _ok(
                    "net_diag",
                    {
                        "final_url": str(resp.url),
                        "status_code": resp.status_code,
                        "redirects": chain,
                        "headers": dict(resp.headers),
                    },
                )
            except Exception as exc:
                return _err("net_diag", f"HTTP header check failed: {exc}")

        return _err("net_diag", f"Unknown action: {action}")


__all__ = ["NetDiagTool"]
