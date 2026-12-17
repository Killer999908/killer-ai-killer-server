"""KILLER Metasploit bridge.

Two modes:
  * 'msf search <name>'  -> msfconsole -q -x "search <name>; exit"
  * 'msf <anything else>' -> drop into interactive msfconsole
"""
from .base import ToolAdapter


class MsfAdapter(ToolAdapter):
    name = "msf"
    description = "Metasploit: 'msf search eternalblue', or 'msf' for the console."

    def run(self, args, target, session):
        low = session.last_raw.lower()
        if "search" in low or (args and args[0] == "search"):
            query = " ".join(args[1:]) if args and args[0] == "search" else " ".join(args)
            return self.executor.run(
                "msfconsole", ["-q", "-x", f"search {query}; exit"], target)
        # interactive console (blocking) — ask for a shorter timeout
        print("[*] Opening Metasploit console. Type 'exit' to return to KILLER.")
        return self.executor.run("msfconsole", ["-q"], target, timeout=3600)
