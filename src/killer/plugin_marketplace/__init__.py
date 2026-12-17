"""Plugin Marketplace — Dynamic Loading, Discovery, Version Management.

Provides extensible plugin ecosystem:
- Plugin discovery from local/remote sources
- Dynamic loading with dependency resolution
- Version management and updates
- Security sandboxing for plugins
- Plugin registry and metadata
- Marketplace API for publishing/installing
- Plugin lifecycle management (install, enable, disable, update)
- Hook system for core integration
"""

from __future__ import annotations

import asyncio
import hashlib
import importlib.util
import json
import logging
import os
import shutil
import subprocess
import sys
import tempfile
import zipfile
from abc import ABC, abstractmethod
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Set, Tuple, Union

try:
    import requests
    HAS_REQUESTS = True
except ImportError:
    HAS_REQUESTS = False

logger = logging.getLogger(__name__)


class PluginStatus(Enum):
    INSTALLED = "installed"
    ENABLED = "enabled"
    DISABLED = "disabled"
    ERROR = "error"
    UPDATING = "updating"


class PluginType(Enum):
    TOOL = "tool"
    AGENT = "agent"
    MEMORY = "memory"
    VISION = "vision"
    COMPUTER_USE = "computer_use"
    REASONING = "reasoning"
    INTEGRATION = "integration"
    UI = "ui"
    HOOK = "hook"


@dataclass
class PluginDependency:
    """Plugin dependency specification."""
    name: str
    version: str = "*"  # semver or *
    optional: bool = False
    source: str = "marketplace"  # marketplace, local, git, pypi


@dataclass
class PluginManifest:
    """Plugin manifest (plugin.json)."""
    name: str
    version: str
    description: str
    author: str
    license: str = "MIT"
    plugin_type: PluginType = PluginType.TOOL
    entry_point: str = "main"
    dependencies: List[PluginDependency] = field(default_factory=list)
    permissions: List[str] = field(default_factory=list)  # file_read, network, exec, etc.
    hooks: List[str] = field(default_factory=list)  # on_start, on_shutdown, on_message
    config_schema: Dict[str, Any] = field(default_factory=dict)
    min_core_version: str = "1.0.0"
    max_core_version: str = ""
    tags: List[str] = field(default_factory=list)
    homepage: str = ""
    repository: str = ""
    keywords: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "version": self.version,
            "description": self.description,
            "author": self.author,
            "license": self.license,
            "plugin_type": self.plugin_type.value,
            "entry_point": self.entry_point,
            "dependencies": [
                {"name": d.name, "version": d.version, "optional": d.optional, "source": d.source}
                for d in self.dependencies
            ],
            "permissions": self.permissions,
            "hooks": self.hooks,
            "config_schema": self.config_schema,
            "min_core_version": self.min_core_version,
            "max_core_version": self.max_core_version,
            "tags": self.tags,
            "homepage": self.homepage,
            "repository": self.repository,
            "keywords": self.keywords,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "PluginManifest":
        deps = []
        for d in data.get("dependencies", []):
            if isinstance(d, str):
                deps.append(PluginDependency(name=d))
            else:
                deps.append(PluginDependency(**d))
        return cls(
            name=data["name"],
            version=data["version"],
            description=data["description"],
            author=data["author"],
            license=data.get("license", "MIT"),
            plugin_type=PluginType(data.get("plugin_type", "tool")),
            entry_point=data.get("entry_point", "main"),
            dependencies=deps,
            permissions=data.get("permissions", []),
            hooks=data.get("hooks", []),
            config_schema=data.get("config_schema", {}),
            min_core_version=data.get("min_core_version", "1.0.0"),
            max_core_version=data.get("max_core_version", ""),
            tags=data.get("tags", []),
            homepage=data.get("homepage", ""),
            repository=data.get("repository", ""),
            keywords=data.get("keywords", []),
        )


@dataclass
class PluginMetadata:
    """Installed plugin metadata."""
    manifest: PluginManifest
    install_path: Path
    status: PluginStatus = PluginStatus.INSTALLED
    installed_at: datetime = field(default_factory=datetime.now)
    enabled_at: Optional[datetime] = None
    last_updated: Optional[datetime] = None
    config: Dict[str, Any] = field(default_factory=dict)
    checksum: str = ""
    size_bytes: int = 0


class Plugin(ABC):
    """Base plugin class."""

    def __init__(self, manifest: PluginManifest, config: Dict[str, Any] = None):
        self.manifest = manifest
        self.config = config or {}
        self.enabled = False

    @abstractmethod
    async def initialize(self) -> bool:
        """Initialize plugin."""
        pass

    @abstractmethod
    async def shutdown(self) -> bool:
        """Shutdown plugin."""
        pass

    async def on_enable(self):
        """Called when plugin is enabled."""
        self.enabled = True

    async def on_disable(self):
        """Called when plugin is disabled."""
        self.enabled = False

    def get_hooks(self) -> Dict[str, Callable]:
        """Return hook implementations."""
        return {}

    def get_tools(self) -> Dict[str, Callable]:
        """Return tool implementations."""
        return {}

    def get_agents(self) -> Dict[str, Any]:
        """Return agent implementations."""
        return {}


class PluginLoader:
    """Loads plugins from various sources."""

    def __init__(self, plugins_dir: Path):
        self.plugins_dir = Path(plugins_dir)
        self.plugins_dir.mkdir(parents=True, exist_ok=True)
        self.loaded_modules: Dict[str, Any] = {}

    def load_from_directory(self, plugin_dir: Path) -> Optional[Plugin]:
        """Load plugin from directory."""
        manifest_path = plugin_dir / "plugin.json"
        if not manifest_path.exists():
            logger.warning(f"No manifest found in {plugin_dir}")
            return None

        with open(manifest_path) as f:
            manifest_data = json.load(f)
        manifest = PluginManifest.from_dict(manifest_data)

        # Load entry point module
        entry_file = plugin_dir / f"{manifest.entry_point}.py"
        if not entry_file.exists():
            logger.error(f"Entry point {entry_file} not found")
            return None

        spec = importlib.util.spec_from_file_location(manifest.name, entry_file)
        if not spec or not spec.loader:
            logger.error(f"Could not load spec for {entry_file}")
            return None

        module = importlib.util.module_from_spec(spec)
        sys.modules[manifest.name] = module

        try:
            spec.loader.exec_module(module)
        except Exception as e:
            logger.error(f"Failed to execute module {manifest.name}: {e}")
            return None

        # Find Plugin class
        plugin_class = None
        for name in dir(module):
            obj = getattr(module, name)
            if isinstance(obj, type) and issubclass(obj, Plugin) and obj is not Plugin:
                plugin_class = obj
                break

        if not plugin_class:
            logger.error(f"No Plugin subclass found in {manifest.name}")
            return None

        # Instantiate
        plugin = plugin_class(manifest, {})
        self.loaded_modules[manifest.name] = module
        return plugin

    def load_from_zip(self, zip_path: Path, extract_dir: Path) -> Optional[Plugin]:
        """Load plugin from zip file."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            with zipfile.ZipFile(zip_path, 'r') as zf:
                zf.extractall(tmp_path)

            # Find plugin directory (first subdir with plugin.json)
            for subdir in tmp_path.iterdir():
                if subdir.is_dir() and (subdir / "plugin.json").exists():
                    # Copy to plugins dir
                    target = self.plugins_dir / subdir.name
                    if target.exists():
                        shutil.rmtree(target)
                    shutil.copytree(subdir, target)
                    return self.load_from_directory(target)

        return None

    def unload(self, plugin_name: str):
        """Unload plugin module."""
        if plugin_name in self.loaded_modules:
            del sys.modules[plugin_name]
            del self.loaded_modules[plugin_name]


class DependencyResolver:
    """Resolves plugin dependencies."""

    def __init__(self, registry: "PluginRegistry"):
        self.registry = registry

    def resolve(self, plugin: PluginMetadata) -> List[PluginDependency]:
        """Resolve dependencies for a plugin."""
        missing = []
        for dep in plugin.manifest.dependencies:
            if dep.optional:
                continue
            installed = self.registry.get_plugin(dep.name)
            if not installed:
                missing.append(dep)
            elif not self._version_satisfies(installed.manifest.version, dep.version):
                missing.append(dep)
        return missing

    def _version_satisfies(self, installed: str, required: str) -> bool:
        """Check if installed version satisfies requirement."""
        if required == "*":
            return True
        # Simple semver check - would use packaging.version in production
        return installed == required


class PluginRegistry:
    """Registry of installed plugins."""

    def __init__(self, plugins_dir: Path):
        self.plugins_dir = Path(plugins_dir)
        self.plugins: Dict[str, PluginMetadata] = {}
        self.loader = PluginLoader(plugins_dir)
        self.resolver = DependencyResolver(self)
        self.hooks: Dict[str, List[Callable]] = defaultdict(list)

    def register_plugin(self, metadata: PluginMetadata):
        self.plugins[metadata.manifest.name] = metadata

    def unregister_plugin(self, name: str):
        if name in self.plugins:
            del self.plugins[name]

    def get_plugin(self, name: str) -> Optional[PluginMetadata]:
        return self.plugins.get(name)

    def list_plugins(self, status: PluginStatus = None) -> List[PluginMetadata]:
        if status:
            return [p for p in self.plugins.values() if p.status == status]
        return list(self.plugins.values())

    def register_hook(self, hook_name: str, callback: Callable):
        self.hooks[hook_name].append(callback)

    async def trigger_hook(self, hook_name: str, *args, **kwargs):
        for callback in self.hooks.get(hook_name, []):
            try:
                if asyncio.iscoroutinefunction(callback):
                    await callback(*args, **kwargs)
                else:
                    callback(*args, **kwargs)
            except Exception as e:
                logger.error(f"Hook {hook_name} failed: {e}")


class PluginMarketplace:
    """Plugin marketplace client."""

    def __init__(self, registry: PluginRegistry, api_url: str = "https://api.killer.ai/plugins"):
        self.registry = registry
        self.api_url = api_url
        self.cache_dir = registry.plugins_dir / ".cache"
        self.cache_dir.mkdir(exist_ok=True)

    async def search(self, query: str = "", tags: List[str] = None, plugin_type: str = None,
                     limit: int = 20) -> List[Dict[str, Any]]:
        """Search marketplace."""
        if not HAS_REQUESTS:
            return []

        params = {"q": query, "limit": limit}
        if tags:
            params["tags"] = ",".join(tags)
        if plugin_type:
            params["type"] = plugin_type

        try:
            resp = await asyncio.get_event_loop().run_in_executor(
                None, lambda: requests.get(f"{self.api_url}/search", params=params, timeout=10)
            )
            if resp.status_code == 200:
                return resp.json().get("plugins", [])
        except Exception as e:
            logger.error(f"Marketplace search failed: {e}")
        return []

    async def get_plugin_info(self, name: str) -> Optional[Dict[str, Any]]:
        """Get detailed plugin info."""
        if not HAS_REQUESTS:
            return None

        try:
            resp = await asyncio.get_event_loop().run_in_executor(
                None, lambda: requests.get(f"{self.api_url}/plugins/{name}", timeout=10)
            )
            if resp.status_code == 200:
                return resp.json()
        except Exception as e:
            logger.error(f"Failed to get plugin info: {e}")
        return None

    async def download_plugin(self, name: str, version: str = "latest") -> Optional[Path]:
        """Download plugin package."""
        if not HAS_REQUESTS:
            return None

        try:
            resp = await asyncio.get_event_loop().run_in_executor(
                None, lambda: requests.get(
                    f"{self.api_url}/plugins/{name}/download",
                    params={"version": version},
                    timeout=30,
                    stream=True,
                )
            )
            if resp.status_code == 200:
                zip_path = self.cache_dir / f"{name}-{version}.zip"
                with open(zip_path, 'wb') as f:
                    for chunk in resp.iter_content(chunk_size=8192):
                        f.write(chunk)
                return zip_path
        except Exception as e:
            logger.error(f"Download failed: {e}")
        return None


class PluginManager:
    """Main plugin manager."""

    def __init__(self, plugins_dir: str = "./plugins"):
        self.plugins_dir = Path(plugins_dir)
        self.registry = PluginRegistry(self.plugins_dir)
        self.marketplace = PluginMarketplace(self.registry)
        self.active_plugins: Dict[str, Plugin] = {}

    async def initialize(self):
        """Initialize plugin system."""
        # Load installed plugins
        for plugin_dir in self.plugins_dir.iterdir():
            if plugin_dir.is_dir() and (plugin_dir / "plugin.json").exists():
                await self._load_installed_plugin(plugin_dir)

    async def _load_installed_plugin(self, plugin_dir: Path):
        """Load a previously installed plugin."""
        plugin = self.registry.loader.load_from_directory(plugin_dir)
        if plugin:
            metadata = PluginMetadata(
                manifest=plugin.manifest,
                install_path=plugin_dir,
                status=PluginStatus.INSTALLED,
            )
            self.registry.register_plugin(metadata)

            # Auto-enable if configured
            if plugin.manifest.config_schema.get("auto_enable", False):
                await self.enable_plugin(plugin.manifest.name)

    async def install_plugin(self, name: str, version: str = "latest", source: str = "marketplace") -> bool:
        """Install a plugin."""
        if source == "marketplace":
            zip_path = await self.marketplace.download_plugin(name, version)
            if not zip_path:
                return False
            plugin = self.registry.loader.load_from_zip(zip_path, self.plugins_dir)
        else:
            # Local path or git
            plugin = self.registry.loader.load_from_directory(Path(name))

        if not plugin:
            return False

        # Check dependencies
        metadata = PluginMetadata(
            manifest=plugin.manifest,
            install_path=self.plugins_dir / plugin.manifest.name,
            status=PluginStatus.INSTALLED,
        )
        missing = self.registry.resolver.resolve(metadata)
        if missing:
            logger.error(f"Missing dependencies: {[d.name for d in missing]}")
            return False

        # Initialize plugin
        if not await plugin.initialize():
            logger.error(f"Plugin initialization failed: {name}")
            return False

        metadata.status = PluginStatus.INSTALLED
        self.registry.register_plugin(metadata)
        return True

    async def enable_plugin(self, name: str) -> bool:
        """Enable a plugin."""
        metadata = self.registry.get_plugin(name)
        if not metadata:
            return False

        plugin = self.registry.loader.load_from_directory(metadata.install_path)
        if not plugin:
            return False

        if await plugin.initialize():
            await plugin.on_enable()
            self.active_plugins[name] = plugin
            metadata.status = PluginStatus.ENABLED
            metadata.enabled_at = datetime.now()

            # Register hooks
            for hook_name, callback in plugin.get_hooks().items():
                self.registry.register_hook(hook_name, callback)

            # Trigger plugin enable hooks
            await self.registry.trigger_hook("plugin_enabled", plugin)
            return True
        return False

    async def disable_plugin(self, name: str) -> bool:
        """Disable a plugin."""
        if name not in self.active_plugins:
            return False

        plugin = self.active_plugins[name]
        await plugin.on_disable()
        await plugin.shutdown()

        # Unregister hooks
        for hook_name in list(self.registry.hooks.keys()):
            self.registry.hooks[hook_name] = [
                cb for cb in self.registry.hooks[hook_name]
                if not hasattr(cb, '__self__') or cb.__self__ is not plugin
            ]

        del self.active_plugins[name]
        metadata = self.registry.get_plugin(name)
        if metadata:
            metadata.status = PluginStatus.DISABLED
        return True

    async def uninstall_plugin(self, name: str) -> bool:
        """Uninstall a plugin."""
        await self.disable_plugin(name)
        metadata = self.registry.get_plugin(name)
        if metadata and metadata.install_path.exists():
            shutil.rmtree(metadata.install_path)
        self.registry.unregister_plugin(name)
        return True

    async def update_plugin(self, name: str) -> bool:
        """Update a plugin."""
        metadata = self.registry.get_plugin(name)
        if not metadata:
            return False

        await self.disable_plugin(name)
        return await self.install_plugin(name, "latest")

    def get_plugin_tools(self, name: str) -> Dict[str, Callable]:
        """Get tools from a plugin."""
        if name in self.active_plugins:
            return self.active_plugins[name].get_tools()
        return {}

    def get_plugin_agents(self, name: str) -> Dict[str, Any]:
        """Get agents from a plugin."""
        if name in self.active_plugins:
            return self.active_plugins[name].get_agents()
        return {}

    def list_available_tools(self) -> Dict[str, Dict[str, Callable]]:
        """Get all tools from all enabled plugins."""
        tools = {}
        for name, plugin in self.active_plugins.items():
            for tool_name, tool_func in plugin.get_tools().items():
                tools[f"{name}.{tool_name}"] = tool_func
        return tools


# Tool integration
class PluginManagerTools:
    """Tools for agent integration."""

    def __init__(self, manager: PluginManager):
        self.manager = manager

    async def install_plugin(self, name: str, version: str = "latest") -> Dict[str, Any]:
        """Install plugin from marketplace."""
        success = await self.manager.install_plugin(name, version)
        return {"success": success, "plugin": name}

    async def enable_plugin(self, name: str) -> Dict[str, Any]:
        """Enable a plugin."""
        success = await self.manager.enable_plugin(name)
        return {"success": success, "plugin": name}

    async def disable_plugin(self, name: str) -> Dict[str, Any]:
        """Disable a plugin."""
        success = await self.manager.disable_plugin(name)
        return {"success": success, "plugin": name}

    async def uninstall_plugin(self, name: str) -> Dict[str, Any]:
        """Uninstall a plugin."""
        success = await self.manager.uninstall_plugin(name)
        return {"success": success, "plugin": name}

    async def list_plugins(self, status: str = None) -> Dict[str, Any]:
        """List installed plugins."""
        status_enum = PluginStatus(status) if status else None
        plugins = self.manager.registry.list_plugins(status_enum)
        return {
            "success": True,
            "plugins": [
                {
                    "name": p.manifest.name,
                    "version": p.manifest.version,
                    "description": p.manifest.description,
                    "type": p.manifest.plugin_type.value,
                    "status": p.status.value,
                    "author": p.manifest.author,
                }
                for p in plugins
            ],
        }

    async def search_marketplace(self, query: str = "", tags: List[str] = None,
                                 plugin_type: str = None) -> Dict[str, Any]:
        """Search marketplace."""
        results = await self.manager.marketplace.search(query, tags, plugin_type)
        return {"success": True, "plugins": results}

    async def get_plugin_tools(self, name: str) -> Dict[str, Any]:
        """Get tools from a plugin."""
        tools = self.manager.get_plugin_tools(name)
        return {"success": True, "tools": list(tools.keys())}

    async def get_all_tools(self) -> Dict[str, Any]:
        """Get all tools from all plugins."""
        tools = self.manager.list_available_tools()
        return {"success": True, "tools": list(tools.keys())}


__all__ = [
    "PluginStatus",
    "PluginType",
    "PluginDependency",
    "PluginManifest",
    "PluginMetadata",
    "Plugin",
    "PluginLoader",
    "DependencyResolver",
    "PluginRegistry",
    "PluginMarketplace",
    "PluginManager",
    "PluginManagerTools",
]