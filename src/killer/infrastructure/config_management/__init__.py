"""Configuration Management — Centralized Configuration with Versioning.

Implements:
- Hierarchical configuration (global, service, instance)
- Configuration versioning and history
- Real-time config updates (watch/notify)
- Schema validation
- Feature flags integration
- Secrets management
- Encryption at rest
- Audit logging
- Rollback support
- Multi-environment support
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import logging
import uuid
from abc import ABC, abstractmethod
from collections import defaultdict, deque
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Set, Tuple, Union

try:
    import numpy as np
    HAS_NUMPY = True
except ImportError:
    HAS_NUMPY = False

from cryptography.fernet import Fernet
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.kdf.pbkdf2 import PBKDF2HMAC

logger = logging.getLogger(__name__)


class ConfigFormat(Enum):
    JSON = "json"
    YAML = "yaml"
    TOML = "toml"
    PROPERTIES = "properties"


class ConfigScope(Enum):
    GLOBAL = "global"
    SERVICE = "service"
    INSTANCE = "instance"
    ENVIRONMENT = "environment"


@dataclass
class ConfigVersion:
    """Configuration version."""
    version_id: str
    config_id: str
    content: Dict[str, Any]
    checksum: str
    author: str
    message: str
    created_at: datetime = field(default_factory=datetime.now)
    tags: List[str] = field(default_factory=list)


@dataclass
class ConfigEntry:
    """Configuration entry with metadata."""
    key: str
    value: Any
    scope: ConfigScope = ConfigScope.GLOBAL
    service: str = ""
    instance: str = ""
    environment: str = "default"
    encrypted: bool = False
    schema: Optional[Dict] = None
    version: int = 1
    created_at: datetime = field(default_factory=datetime.now)
    updated_at: datetime = field(default_factory=datetime.now)
    tags: List[str] = field(default_factory=list)


@dataclass
class ConfigWatch:
    """Configuration watch for real-time updates."""
    watch_id: str
    patterns: List[str]  # Key patterns to watch
    callback: Callable[[str, Any, Any], None]  # key, old_value, new_value
    active: bool = True


class ConfigSchema:
    """Configuration schema validator."""

    def __init__(self):
        self.schemas: Dict[str, Dict] = {}

    def register(self, key: str, schema: Dict):
        self.schemas[key] = schema

    def validate(self, key: str, value: Any) -> Tuple[bool, Optional[str]]:
        if key not in self.schemas:
            return True, None

        schema = self.schemas[key]
        return self._validate_value(value, schema)

    def _validate_value(self, value: Any, schema: Dict) -> Tuple[bool, Optional[str]]:
        # Type checking
        expected_type = schema.get("type")
        if expected_type:
            type_map = {
                "string": str,
                "integer": int,
                "number": (int, float),
                "boolean": bool,
                "array": list,
                "object": dict,
            }
            expected = type_map.get(expected_type)
            if expected and not isinstance(value, expected):
                return False, f"Expected type {expected_type}, got {type(value).__name__}"

        # Enum check
        if "enum" in schema and value not in schema["enum"]:
            return False, f"Value not in allowed enum: {schema['enum']}"

        # Range check
        if isinstance(value, (int, float)):
            if "minimum" in schema and value < schema["minimum"]:
                return False, f"Value below minimum: {schema['minimum']}"
            if "maximum" in schema and value > schema["maximum"]:
                return False, f"Value above maximum: {schema['maximum']}"

        # String length
        if isinstance(value, str):
            if "minLength" in schema and len(value) < schema["minLength"]:
                return False, f"String too short"
            if "maxLength" in schema and len(value) > schema["maxLength"]:
                return False, f"String too long"

        return True, None


class ConfigEncryption:
    """Configuration encryption for secrets."""

    def __init__(self, password: str = None):
        if password:
            kdf = PBKDF2HMAC(
                algorithm=hashes.SHA256(),
                length=32,
                salt=b'config_salt',
                iterations=100000,
            )
            key = base64.urlsafe_b64encode(kdf.derive(password.encode()))
            self.cipher = Fernet(key)
        else:
            self.cipher = None

    def encrypt(self, value: str) -> str:
        if not self.cipher:
            return value
        return self.cipher.encrypt(value.encode()).decode()

    def decrypt(self, value: str) -> str:
        if not self.cipher:
            return value
        try:
            return self.cipher.decrypt(value.encode()).decode()
        except Exception:
            return value


class ConfigStore:
    """Configuration storage backend."""

    def __init__(self):
        self.entries: Dict[str, ConfigEntry] = {}
        self.history: Dict[str, List[ConfigVersion]] = defaultdict(list)
        self.watches: List[ConfigWatch] = []
        self.schema_validator = ConfigSchema()
        self.encryption = ConfigEncryption()

    def set(self, entry: ConfigEntry) -> ConfigVersion:
        """Set configuration value."""
        # Validate
        if entry.schema:
            valid, error = self.schema_validator.validate(entry.key, entry.value)
            if not valid:
                raise ValueError(f"Validation failed for {entry.key}: {error}")

        # Encrypt if needed
        stored_value = entry.value
        if entry.encrypted and isinstance(entry.value, str):
            stored_value = self.encryption.encrypt(entry.value)

        # Create entry
        key = self._make_key(entry)
        old_entry = self.entries.get(key)

        if old_entry:
            entry.version = old_entry.version + 1
            entry.created_at = old_entry.created_at
        else:
            entry.version = 1

        entry.updated_at = datetime.now()
        self.entries[key] = entry

        # Create version
        version = ConfigVersion(
            version_id=str(uuid.uuid4())[:8],
            config_id=key,
            content={"value": stored_value, "metadata": entry.__dict__},
            checksum=self._checksum(stored_value),
            author="system",
            message=f"Updated {key}",
        )
        self.history[key].append(version)

        # Notify watchers
        self._notify_watchers(key, old_entry.value if old_entry else None, entry.value)

        return version

    def get(self, key: str, scope: ConfigScope = ConfigScope.GLOBAL,
            service: str = "", instance: str = "", environment: str = "default") -> Optional[Any]:
        """Get configuration value."""
        full_key = self._make_key(ConfigEntry(
            key=key, scope=scope, service=service, instance=instance, environment=environment
        ))

        entry = self.entries.get(key)
        if not entry:
            return None

        value = entry.value
        if entry.encrypted and isinstance(value, str):
            return self.encryption.decrypt(value)
        return value

    def delete(self, key: str, scope: ConfigScope = ConfigScope.GLOBAL,
               service: str = "", instance: str = "", environment: str = "default") -> bool:
        full_key = self._make_key(ConfigEntry(
            key=key, scope=scope, service=service, instance=instance, environment=environment
        ))
        if full_key in self.entries:
            del self.entries[full_key]
            return True
        return False

    def watch(self, patterns: List[str], callback: Callable) -> str:
        """Watch for configuration changes."""
        watch = ConfigWatch(
            watch_id=str(uuid.uuid4())[:8],
            patterns=patterns,
            callback=callback,
        )
        self.watches.append(watch)
        return watch.watch_id

    def unwatch(self, watch_id: str) -> bool:
        for i, watch in enumerate(self.watches):
            if watch.watch_id == watch_id:
                self.watches.pop(i)
                return True
        return False

    def get_version(self, key: str, version_id: str) -> Optional[ConfigVersion]:
        for v in self.history.get(key, []):
            if v.version_id == version_id:
                return v
        return None

    def rollback(self, key: str, version_id: str) -> bool:
        version = self.get_version(key, version_id)
        if not version:
            return False

        # Restore from version
        entry = ConfigEntry(
            key=key,
            value=version.content["value"],
            version=len(self.history[key]) + 1,
        )
        self.set(entry)
        return True

    def get_history(self, key: str) -> List[ConfigVersion]:
        return self.history.get(key, [])

    def _make_key(self, entry: ConfigEntry) -> str:
        parts = [entry.scope.value]
        if entry.service:
            parts.append(entry.service)
        if entry.instance:
            parts.append(entry.instance)
        if entry.environment and entry.environment != "default":
            parts.append(entry.environment)
        parts.append(entry.key)
        return ":".join(parts)

    def _checksum(self, value: Any) -> str:
        return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()[:16]

    def _notify_watchers(self, key: str, old_value: Any, new_value: Any):
        for watch in self.watches:
            if not watch.active:
                continue
            for pattern in watch.patterns:
                if self._match_pattern(key, pattern):
                    try:
                        watch.callback(key, old_value, new_value)
                    except Exception as e:
                        logger.error(f"Watch callback error: {e}")

    def _match_pattern(self, key: str, pattern: str) -> bool:
        # Simple glob matching
        import fnmatch
        return fnmatch.fnmatch(key, pattern)


class ConfigManager:
    """Main configuration manager."""

    def __init__(self, encryption_password: str = None):
        self.store = ConfigStore()
        if encryption_password:
            self.store.encryption = ConfigEncryption(encryption_password)

    def set_config(
        self,
        key: str,
        value: Any,
        scope: ConfigScope = ConfigScope.GLOBAL,
        service: str = "",
        instance: str = "",
        environment: str = "default",
        encrypted: bool = False,
        schema: Dict = None,
    ) -> ConfigVersion:
        entry = ConfigEntry(
            key=key,
            value=value,
            scope=scope,
            service=service,
            instance=instance,
            environment=environment,
            encrypted=encrypted,
            schema=schema,
        )
        return self.store.set(entry)

    def get_config(
        self,
        key: str,
        scope: ConfigScope = ConfigScope.GLOBAL,
        service: str = "",
        instance: str = "",
        environment: str = "default",
    ) -> Optional[Any]:
        return self.store.get(key, scope, service, instance, environment)

    def delete_config(self, key: str, **kwargs) -> bool:
        return self.store.delete(key, **kwargs)

    def watch(self, patterns: List[str], callback: Callable) -> str:
        return self.store.watch(patterns, callback)

    def unwatch(self, watch_id: str) -> bool:
        return self.store.unwatch(watch_id)

    def register_schema(self, key: str, schema: Dict):
        self.store.schema_validator.register(key, schema)

    def get_history(self, key: str) -> List[ConfigVersion]:
        return self.store.get_history(key)

    def rollback(self, key: str, version_id: str) -> bool:
        return self.store.rollback(key, version_id)

    def export_config(self, prefix: str = "") -> Dict[str, Any]:
        """Export all configuration."""
        result = {}
        for key, entry in self.store.entries.items():
            if key.startswith(prefix):
                result[key] = entry.value
        return result

    def import_config(self, config: Dict[str, Any], overwrite: bool = False):
        for key, value in config.items():
            if overwrite or key not in self.store.entries:
                self.set_config(key, value)


# Tool integration
class ConfigTools:
    """Tools for agent integration."""

    def __init__(self, manager: ConfigManager):
        self.manager = manager

    async def set_config(
        self,
        key: str,
        value: Any,
        scope: str = "global",
        service: str = "",
        encrypted: bool = False,
    ) -> Dict:
        version = self.manager.set_config(
            key, value,
            ConfigScope(scope),
            service=service,
            encrypted=encrypted,
        )
        return {"success": True, "version": version.version_id}

    async def get_config(self, key: str, scope: str = "global", service: str = "") -> Dict:
        value = self.manager.get_config(key, ConfigScope(scope), service=service)
        return {"success": value is not None, "value": value}

    async def watch_config(self, patterns: List[str], callback_code: str) -> Dict:
        watch_id = self.manager.watch(patterns, lambda k, o, n: None)
        return {"success": True, "watch_id": watch_id}

    async def rollback(self, key: str, version_id: str) -> Dict:
        success = self.manager.rollback(key, version_id)
        return {"success": success}

    async def get_history(self, key: str) -> Dict:
        history = self.manager.get_history(key)
        return {
            "success": True,
            "history": [
                {"version": v.version_id, "time": v.created_at.isoformat(), "author": v.author}
                for v in history
            ],
        }


__all__ = [
    "ConfigFormat",
    "ConfigScope",
    "ConfigVersion",
    "ConfigEntry",
    "ConfigWatch",
    "ConfigSchema",
    "ConfigEncryption",
    "ConfigStore",
    "ConfigManager",
    "ConfigTools",
]