"""Example KILLER plugin: offline GeoIP lookup using the MaxMind-free IP2Location LITE
style CSV if present, else a tiny built-in country map. Shows the plugin API.

To add a NEW feature to KILLER: copy this file, rename the class, change
`name`, `patterns`, and write your logic in `run()`. Drop it in plugins/.
"""
import ipaddress
from pathlib import Path

GEO_CSV = Path(__file__).resolve().parent.parent / "data" / "ip_country.csv"

# tiny fallback map (start_ip, end_ip, country) — extend freely
TINY = [
    (ipaddress.ip_address("8.8.8.8"), ipaddress.ip_address("8.8.8.8"), "US"),
    (ipaddress.ip_address("1.1.1.1"), ipaddress.ip_address("1.1.1.1"), "AU"),
    (ipaddress.ip_address("9.9.9.9"), ipaddress.ip_address("9.9.9.9"), "US"),
]


class PLUGIN:
    name = "geoip"
    description = "Offline GeoIP country lookup: 'geoip <ip>'"
    patterns = ["geoip", "country of", "where is this ip", "which country"]

    def __init__(self):
        self.csv = []
        if GEO_CSV.exists():
            for line in GEO_CSV.read_text().splitlines()[1:]:
                parts = line.split(",")
                if len(parts) >= 3:
                    try:
                        self.csv.append((ipaddress.ip_address(parts[0]),
                                         ipaddress.ip_address(parts[1]),
                                         parts[2].strip()))
                    except ValueError:
                        continue

    def run(self, args, executor, session):
        if not args:
            return print("[!] usage: geoip <ip>")
        ip = args[0]
        try:
            addr = ipaddress.ip_address(ip)
        except ValueError:
            return print(f"[!] {ip} is not a valid IP")
        for s, e, c in self.csv:
            if s <= addr <= e:
                return print(f"[+] {ip} -> {c}")
        for s, e, c in TINY:
            if s <= addr <= e:
                return print(f"[+] {ip} -> {c}")
        print(f"[-] {ip} not in local GeoIP database (drop a CSV in data/ip_country.csv)")
