"""KILLER Brain — turns natural language into tool actions.

Two modes:
  1. Rules (default, zero dependencies, 100% offline)
  2. Local LLM via Ollama (optional; much better at understanding)
The LLM answer must be strict JSON, so we ask for a one-line JSON object.
"""
import json
import re
import shlex
import urllib.request

# ---------------------------------------------------------------------------
# Target / arg extraction
# ---------------------------------------------------------------------------

IPV4_RE = r"\b(?:\d{1,3}\.){3}\d{1,3}\b"
URL_RE = r"https?://[^\s'\"]+"
HOST_RE = r"\b(?:[a-zA-Z0-9](?:[a-zA-Z0-9-]{0,61}[a-zA-Z0-9])?\.)+[a-zA-Z]{2,}\b"
FLAG_RE = r"(?:-[A-Za-z0-9]+\s*(?:[^\s'\"]+)?)|(?:--[A-Za-z0-9-]+(?:\s*=\s*[^\s'\"]+)?)"

TOOL_NAMES = {
    "nmap": "nmap", "scan": "nmap", "ports": "nmap",
    "whois": "whois",
    "dig": "dig", "dns": "dig", "lookup": "dig", "resolve": "dig",
    "ping": "ping",
    "curl": "curl", "headers": "curl",
    "nikto": "nikto",
    "whatweb": "whatweb", "fingerprint": "whatweb",
    "gobuster": "gobuster", "dir": "gobuster", "directories": "gobuster",
    "ffuf": "ffuf", "fuzz": "ffuf",
    "sqlmap": "sqlmap", "sqli": "sqlmap",
    "msf": "msf", "metasploit": "msf", "exploit": "msf",
    "traceroute": "traceroute", "trace": "traceroute",
}

# canonical binary names that may be invoked directly ("nmap -sV host")
CANONICAL = sorted(set(TOOL_NAMES.values()))

# intent -> (tool, keywords, description)
RULES = [
    ("ping", "ping", ["ping", "alive", "is it up", "check host", "reachable"],
     "ping <target> — check if a host is alive"),
    ("nmap", "nmap", ["nmap", "port scan", "scan ports", "open ports", "scan ",
                      "enumeration", "recon "],
     "nmap <target> — port/service scan (add -A for aggressive)"),
    ("whois", "whois", ["whois", "owner", "registration", "domain info"],
     "whois <target> — domain/IP registration info"),
    ("dig", "dig", ["dig", "dns", "lookup", "resolve", "records"],
     "dig <target> — DNS records (add 'mx', 'ns', 'txt', 'any')"),
    ("curl", "curl", ["curl", "http header", "fetch ", "grab", "get header"],
     "curl <target> — fetch HTTP headers"),
    ("whatweb", "whatweb", ["whatweb", "what web", "cms", "fingerprint", "stack"],
     "whatweb <target> — identify web technology/CMS"),
    ("gobuster", "gobuster", ["gobuster", "directory", "dir brute", "directories",
                              "find paths", "hidden paths"],
     "gobuster <target> — brute-force web directories"),
    ("nikto", "nikto", ["nikto", "web vuln", "web vulnerability", "vuln scan web"],
     "nikto <target> — web server vulnerability scan"),
    ("ffuf", "ffuf", ["ffuf", "fuzz", "brute force ", "bruteforce"],
     "ffuf <target> — fuzzing (needs -w wordlist)"),
    ("sqlmap", "sqlmap", ["sqlmap", "sql injection", "sqli", "inject"],
     "sqlmap <url> — SQL injection test (add -u <url> for direct)"),
    ("msf", "msf", ["metasploit", "msf", "exploit", "payload", "shell"],
     "msf — metasploit console / search <exploit>"),
    ("traceroute", "traceroute", ["traceroute", "trace route", "route to"],
     "traceroute <target> — trace network path"),
    ("status", "status", ["status", "tools", "what do you have", "capabilites", "features"],
     "status — show loaded tools and plugins"),
    ("help", "help", ["help", "what can you do", "commands", "usage"],
     "help — this list"),
    ("exit", "exit", ["exit", "quit", "bye", "shutdown", "goodbye", "stop"],
     "exit — leave KILLER"),
]

# Fast scan shorthand -> nmap flags
NMAP_FAST = ["fast", "quick", "top ports", "-F"]
NMAP_FULL = ["full", "all ports", "-p-"]
NMAP_AGG  = ["aggressive", "aggr", "-A"]
NMAP_SVC  = ["version", "-sV", "service detect"]


def extract_target(text: str) -> str | None:
    text = text.strip()
    for pat in (URL_RE, IPV4_RE, HOST_RE):
        m = re.search(pat, text)
        if m:
            return m.group(0).rstrip(".,;:!?")
    return None


def extract_flags(text: str) -> list[str]:
    """Grab things like -A -sV -T4 -p 22,80 --script vuln from the sentence."""
    # drop flag values we already understand as target tokens
    text = re.sub(IPV4_RE, " ", text)
    text = re.sub(URL_RE, " ", text)
    text = re.sub(HOST_RE, " ", text)
    flags = re.findall(FLAG_RE, text)
    return [f.strip() for f in flags if f.strip()]


class Brain:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        llm = cfg.get("llm", {})
        self.llm_enabled = bool(llm.get("enabled"))
        self.llm_host = llm.get("host", "localhost:11434")
        self.llm_model = llm.get("model", "qwen2.5:3b")

    # -- rule engine -------------------------------------------------------
    def parse_rules(self, text: str) -> dict | None:
        low = " " + text.lower() + " "
        for intent, tool, kws, desc in RULES:
            for kw in kws:
                if kw in low:
                    return {"tool": tool, "raw": text}
        return None

    # -- optional local LLM ------------------------------------------------
    def llm_available(self) -> bool:
        if not self.llm_enabled:
            return False
        try:
            req = urllib.request.Request(
                f"http://{self.llm_host}/api/tags", method="GET")
            with urllib.request.urlopen(req, timeout=2) as r:
                return r.status == 200
        except Exception:
            return False

    def parse_llm(self, text: str) -> dict | None:
        prompt = (
            "You are KILLER, an offline pentest command parser. "
            f"Available tools: {', '.join(sorted(TOOL_NAMES.values()))}. "
            "Reply with ONE line of strict JSON only, no markdown: "
            '{"tool":"<one tool name>","target":"<ip/domain/url or \"\">",'
            '"flags":"<extra flags like -A -p- or \"\">"}. '
            f"User: {text}"
        )
        body = json.dumps({
            "model": self.llm_model, "stream": False, "format": "json",
            "messages": [{"role": "user", "content": prompt}],
        }).encode()
        req = urllib.request.Request(
            f"http://{self.llm_host}/api/chat",
            data=body, headers={"Content-Type": "application/json"}, method="POST")
        with urllib.request.urlopen(req, timeout=120) as r:
            data = json.loads(r.read().decode())
        content = data.get("message", {}).get("content", "")
        parsed = json.loads(content)
        tool = str(parsed.get("tool", "")).strip().lower()
        if tool not in TOOL_NAMES.values():
            return None
        return {
            "tool": tool,
            "raw": text,
            "target": str(parsed.get("target", "")).strip() or None,
            "flags": str(parsed.get("flags", "")).strip() or None,
        }

    # -- main entry --------------------------------------------------------
    def parse(self, text: str) -> dict:
        text = text.strip()
        result = {"raw": text, "tool": None, "target": None,
                  "flags": [], "direct": None}
        if not text:
            return result

        # direct tool invocation, e.g. "nmap -sV example.com"
        # only for real binary names — aliases like "scan"/"dir" go through rules
        first = text.split()[0].lower().rstrip(":")
        if first in CANONICAL and len(text.split()) > 1:
            result["tool"] = TOOL_NAMES[first]
            result["direct"] = text
            toks = shlex.split(text)
            tgt = extract_target(text)
            result["target"] = tgt
            result["direct_args"] = [t for t in toks[1:] if t != tgt] if tgt else toks[1:]
            return result

        # rules first (deterministic for known commands),
        # LLM as smart fallback for novel phrasing
        parsed = self.parse_rules(text)
        if parsed is None and self.llm_available():
            try:
                parsed = self.parse_llm(text)
            except Exception:
                parsed = None
        if parsed is None:
            result["tool"] = None
            return result

        result["tool"] = parsed["tool"]
        result["target"] = parsed.get("target") or extract_target(text)
        if parsed.get("flags"):
            # only keep real dash-flags; words like fast/full are handled by adapters
            result["flags"] = [f for f in shlex.split(parsed["flags"]) if f.startswith("-")]
        else:
            result["flags"] = extract_flags(text)
        return result
