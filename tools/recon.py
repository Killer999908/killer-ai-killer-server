"""KILLER recon adapters: nmap, ping, whois, dig, curl, traceroute."""
from .base import ToolAdapter


class NmapAdapter(ToolAdapter):
    name = "nmap"
    description = "Port/service scan. Words like 'fast', 'full', 'aggressive' auto-add flags."

    def run(self, args, target, session):
        flags = list(args)
        raw = session.last_raw.lower()
        if any(k in raw for k in ("fast", "quick", "top ports")):
            flags += ["-F", "-T4"]
        if any(k in raw for k in ("full", "all ports")):
            flags += ["-p-"]
        if any(k in raw for k in ("aggressive", "aggr")):
            flags += ["-A"]
        if any(k in raw for k in ("version", "service")):
            flags += ["-sV"]
        if not any(f.startswith("-s") or f.startswith("-p") for f in flags):
            flags = ["-sV", "-T4"] + flags
        if target and target not in flags:
            flags.append(target)
        if not flags or flags == ["-sV", "-T4"]:
            return {"ok": False, "tool": self.name,
                    "output": "[!] nmap needs a target, e.g. 'nmap 10.0.0.1' or 'scan example.com'"}
        return self.executor.run("nmap", flags, target)


class PingAdapter(ToolAdapter):
    name = "ping"
    description = "Check if a host is alive."

    def run(self, args, target, session):
        if not target:
            return {"ok": False, "tool": self.name,
                    "output": "[!] ping needs a target, e.g. 'ping 10.0.0.1'"}
        if target in args:
            args = [a for a in args if a != target]
        return self.executor.run("ping", ["-c", "4"] + args + [target], target)


class WhoisAdapter(ToolAdapter):
    name = "whois"
    description = "Domain/IP registration info."

    def run(self, args, target, session):
        if not target:
            return {"ok": False, "tool": self.name,
                    "output": "[!] whois needs a domain or IP"}
        return self.executor.run("whois", args + [target], target)


class DigAdapter(ToolAdapter):
    name = "dig"
    description = "DNS records. Say 'dig example.com mx' for specific record types."

    def run(self, args, target, session):
        rtype = None
        for r in ("a", "aaaa", "mx", "ns", "txt", "soa", "any", "cname"):
            if r in session.last_raw.lower():
                rtype = r
                break
        if not target:
            return {"ok": False, "tool": self.name,
                    "output": "[!] dig needs a domain, e.g. 'dig example.com'"}
        args = [a for a in args if a != target]
        return self.executor.run("dig", args + ([rtype] if rtype else []) + [target], target)


class CurlAdapter(ToolAdapter):
    name = "curl"
    description = "Fetch HTTP headers / page. Say 'curl -X POST ...' for direct args."

    def run(self, args, target, session):
        flags = list(args)
        if not any(f.startswith("-") for f in flags):
            flags = ["-sS", "-I"]
        if target and target not in flags:
            flags.append(target)
        return self.executor.run("curl", flags, target)


class TracerouteAdapter(ToolAdapter):
    name = "traceroute"
    description = "Trace network path to a host."

    def run(self, args, target, session):
        if not target:
            return {"ok": False, "tool": self.name, "output": "[!] need a target"}
        return self.executor.run("traceroute", args + [target], target)
