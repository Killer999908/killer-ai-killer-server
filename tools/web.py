"""KILLER web & app-layer adapters: whatweb, nikto, gobuster, ffuf, sqlmap."""
from .base import ToolAdapter


class WhatWebAdapter(ToolAdapter):
    name = "whatweb"
    description = "Identify web technologies / CMS."

    def run(self, args, target, session):
        if not target:
            return {"ok": False, "tool": self.name,
                    "output": "[!] whatweb needs a URL, e.g. 'whatweb http://example.com'"}
        return self.executor.run("whatweb", args + [target], target)


class NiktoAdapter(ToolAdapter):
    name = "nikto"
    description = "Web server vulnerability scan."

    def run(self, args, target, session):
        if not target:
            return {"ok": False, "tool": self.name,
                    "output": "[!] nikto needs a URL, e.g. 'nikto http://example.com'"}
        flags = args + [target]
        if not any(f.startswith("-h") for f in args):
            flags = ["-h", target] + [f for f in args if f != target]
        return self.executor.run("nikto", flags, target)


class GobusterAdapter(ToolAdapter):
    name = "gobuster"
    description = "Web directory brute-force."

    def run(self, args, target, session):
        if not target:
            return {"ok": False, "tool": self.name,
                    "output": "[!] gobuster needs a URL, e.g. 'gobuster http://example.com'"}
        flags = list(args)
        if not any(f == "-w" or f.startswith("-w ") for f in flags):
            wl = session.cfg.get("wordlist", "/usr/share/wordlists/dirb/common.txt")
            flags += ["-w", wl]
        flags += ["-u", target]
        return self.executor.run("gobuster", flags, target)


class FfufAdapter(ToolAdapter):
    name = "ffuf"
    description = "Fuzzing. Provide a wordlist with -w and FUZZ placeholder."

    def run(self, args, target, session):
        flags = list(args)
        if not target and not any(f.startswith("-u") for f in flags):
            return {"ok": False, "tool": self.name,
                    "output": "[!] ffuf needs a URL, e.g. 'ffuf http://example.com/FUZZ -w wordlist.txt'"}
        if not any(f == "-w" for f in flags):
            wl = session.cfg.get("wordlist", "/usr/share/wordlists/dirb/common.txt")
            flags += ["-w", wl]
        if target and not any(f.startswith("-u") for f in flags):
            flags += ["-u", target]
        return self.executor.run("ffuf", flags, target)


class SqlmapAdapter(ToolAdapter):
    name = "sqlmap"
    description = "SQL injection testing. Use 'sqlmap -u <url> --dbs' for direct args."

    def run(self, args, target, session):
        flags = list(args)
        if target and target.startswith(("http://", "https://")):
            if "-u" in flags and target not in flags:
                # direct call like 'sqlmap -u URL --dbs' may have lost URL from args
                idx = flags.index("-u")
                flags = flags[:idx + 1] + [target] + flags[idx + 1:]
            elif "-u" not in flags:
                flags = ["-u", target] + flags
        if not flags:
            return {"ok": False, "tool": self.name,
                    "output": "[!] sqlmap needs a URL: 'sqlmap -u http://site/page?id=1 --dbs'"}
        return self.executor.run("sqlmap", flags, target)
