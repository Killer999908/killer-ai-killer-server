"""KILLER plugin loader.

Any .py file dropped into the plugins/ folder is loaded automatically.
A plugin is a class with:
    name        : str   (invocation name, e.g. "geoip")
    description : str
    patterns    : list[str]  (keywords the brain should match)
    run(args: list[str], executor, session) -> None

This is how KILLER grows "unlimited" features — write once, drop it in, done.
"""
import importlib.util
import sys
from pathlib import Path

PLUGIN_DIR = Path(__file__).resolve().parent.parent / "plugins"


class PluginManager:
    def __init__(self):
        self.plugins: dict[str, object] = {}

    def load_all(self) -> list[str]:
        self.plugins.clear()
        if not PLUGIN_DIR.exists():
            return []
        for py in sorted(PLUGIN_DIR.glob("*.py")):
            if py.name.startswith("_"):
                continue
            try:
                mod_name = f"killer_plugin_{py.stem}"
                spec = importlib.util.spec_from_file_location(mod_name, py)
                mod = importlib.util.module_from_spec(spec)
                sys.modules[mod_name] = mod
                spec.loader.exec_module(mod)
                cls = getattr(mod, "PLUGIN", None)
                if cls is None:
                    # fall back to first class defined in the module
                    cls = next((v for v in vars(mod).values()
                                if isinstance(v, type) and hasattr(v, "patterns")), None)
                if cls:
                    inst = cls()
                    self.plugins[inst.name] = inst
            except Exception as e:  # noqa: BLE001
                print(f"[!] Failed to load plugin {py.name}: {e}")
        return list(self.plugins.keys())

    def find(self, text: str) -> tuple[object | None, str]:
        low = text.lower()
        for name, plug in self.plugins.items():
            for pat in getattr(plug, "patterns", []):
                if pat.lower() in low:
                    return plug, name
        return None, ""

    def list_plugins(self) -> list[str]:
        return list(self.plugins.keys())
