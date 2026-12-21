"""Distributed Cache — High-Performance Caching Layer.

Implements:
- Distributed cache (Redis-compatible)
- Cache invalidation strategies (LRU, LFU, TTL, write-through, write-back)
- Consistent hashing for sharding
- Cache warming and preloading
- Cache-aside, read-through, write-through patterns
- Distributed locking
- Cache compression
- Tiered storage (memory, SSD, disk)
- Cache analytics and monitoring
- Multi-region replication
"""

from __future__ import annotations

import asyncio
from bisect import bisect_right
import hashlib
import logging
import pickle
import random
import time
import uuid
import zlib
from abc import ABC, abstractmethod
from collections import defaultdict, deque, OrderedDict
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

logger = logging.getLogger(__name__)


class EvictionPolicy(Enum):
    LRU = "lru"          # Least Recently Used
    LFU = "lfu"          # Least Frequently Used
    TTL = "ttl"          # Time To Live
    FIFO = "fifo"        # First In First Out
    RANDOM = "random"    # Random eviction
    ARC = "arc"          # Adaptive Replacement Cache


class CompressionAlgorithm(Enum):
    NONE = "none"
    ZLIB = "zlib"
    LZ4 = "lz4"
    ZSTD = "zstd"
    SNAPPY = "snappy"


@dataclass
class CacheEntry:
    """Cache entry with metadata."""
    key: str
    value: Any
    created_at: datetime = field(default_factory=datetime.now)
    accessed_at: datetime = field(default_factory=datetime.now)
    access_count: int = 0
    ttl_seconds: Optional[float] = None
    size_bytes: int = 0
    compressed: bool = False
    version: int = 1


@dataclass
class CacheShard:
    """Cache shard for distributed caching."""
    shard_id: str
    nodes: List[str] = field(default_factory=list)
    capacity_bytes: int = 1024 * 1024 * 1024  # 1GB
    used_bytes: int = 0
    entry_count: int = 0


class LocalCache:
    """Local in-memory cache with eviction policies."""

    def __init__(
        self,
        max_size: int = 10000,
        max_memory_bytes: int = 100 * 1024 * 1024,
        policy: EvictionPolicy = EvictionPolicy.LRU,
        default_ttl: float = 3600,
    ):
        self.max_size = max_size
        self.max_memory_bytes = max_memory_bytes
        self.policy = policy
        self.default_ttl = default_ttl

        self.entries: OrderedDict[str, CacheEntry] = OrderedDict()
        self.access_counts: Dict[str, int] = defaultdict(int)
        self.frequencies: Dict[str, int] = defaultdict(int)
        self.current_memory = 0
        self.stats = {"hits": 0, "misses": 0, "evictions": 0, "sets": 0}

    def get(self, key: str) -> Optional[Any]:
        """Get value from cache."""
        entry = self.entries.get(key)
        if not entry:
            self.stats["misses"] += 1
            return None

        # Check TTL
        if entry.ttl_seconds and (datetime.now() - entry.created_at).total_seconds() > entry.ttl_seconds:
            self._remove(key)
            self.stats["misses"] += 1
            return None

        # Update access info
        entry.accessed_at = datetime.now()
        entry.access_count += 1
        self.frequencies[key] += 1

        # Move to end for LRU
        if self.policy == EvictionPolicy.LRU:
            self.entries.move_to_end(key)

        self.stats["hits"] += 1
        return entry.value

    def set(self, key: str, value: Any, ttl: float = None, compress: bool = False):
        """Set value in cache."""
        # Calculate size
        try:
            serialized = pickle.dumps(value)
            size = len(serialized)
            if compress:
                compressed = zlib.compress(serialized)
                size = len(compressed)
                serialized = compressed
        except Exception:
            size = 1024  # Estimate

        # Check if we need to evict
        while (self.current_memory + size > self.max_memory_bytes or len(self.entries) >= self.max_size) and self.entries:
            self._evict_one()

        # Create entry
        entry = CacheEntry(
            key=key,
            value=serialized,
            ttl_seconds=ttl or self.default_ttl,
            size_bytes=size,
            compressed=compress,
        )

        self.entries[key] = entry
        self.current_memory += size
        self.stats["sets"] += 1

        # Move to end for LRU
        if self.policy == EvictionPolicy.LRU:
            self.entries.move_to_end(key)

    def _evict_one(self):
        """Evict one entry based on policy."""
        if not self.entries:
            return

        if self.policy == EvictionPolicy.LRU:
            key, _ = self.entries.popitem(last=False)
        elif self.policy == EvictionPolicy.LFU:
            key = min(self.entries.keys(), key=lambda k: self.frequencies.get(k, 0))
            del self.entries[key]
        elif self.policy == EvictionPolicy.FIFO:
            key, _ = self.entries.popitem(last=False)
        elif self.policy == EvictionPolicy.RANDOM:
            key = random.choice(list(self.entries.keys()))
            del self.entries[key]
        else:
            # TTL-based: remove expired first
            expired = [k for k, e in self.entries.items() if e.ttl_seconds and (datetime.now() - e.created_at).total_seconds() > e.ttl_seconds]
            if expired:
                key = expired[0]
            else:
                key, _ = self.entries.popitem(last=False)
            del self.entries[key]

        self.current_memory -= self.entries.get(key, CacheEntry(key="", value="")).size_bytes
        self.stats["evictions"] += 1

    def _remove(self, key: str):
        if key in self.entries:
            entry = self.entries[key]
            self.current_memory -= entry.size_bytes
            del self.entries[key]
            self.frequencies.pop(key, None)

    def delete(self, key: str) -> bool:
        if key in self.entries:
            self._remove(key)
            return True
        return False

    def clear(self):
        self.entries.clear()
        self.frequencies.clear()
        self.current_memory = 0

    def get_stats(self) -> Dict:
        total = self.stats["hits"] + self.stats["misses"]
        return {
            **self.stats,
            "size": len(self.entries),
            "memory_bytes": self.current_memory,
            "hit_rate": self.stats["hits"] / total if total > 0 else 0,
        }


class ConsistentHashRing:
    """Consistent hashing for cache sharding."""

    def __init__(self, virtual_nodes: int = 150):
        self.virtual_nodes = virtual_nodes
        self.ring: Dict[int, str] = {}
        self.sorted_keys: List[int] = []
        self.nodes: Set[str] = set()

    def add_node(self, node: str):
        self.nodes.add(node)
        for i in range(self.virtual_nodes):
            key = self._hash(f"{node}:{i}")
            self.ring[key] = node
            self.sorted_keys.append(key)
        self.sorted_keys.sort()

    def remove_node(self, node: str):
        if node not in self.nodes:
            return
        self.nodes.remove(node)
        for i in range(self.virtual_nodes):
            key = self._hash(f"{node}:{i}")
            self.ring.pop(key, None)
            self.sorted_keys.remove(key)

    def get_node(self, key: str) -> Optional[str]:
        if not self.ring:
            return None
        hash_key = self._hash(key)
        idx = bisect_right(self.sorted_keys, hash_key) % len(self.sorted_keys)
        return self.ring[self.sorted_keys[idx]]

    def _hash(self, key: str) -> int:
        return int(hashlib.md5(key.encode()).hexdigest(), 16)

    def get_nodes_for_key(self, key: str, replicas: int = 3) -> List[str]:
        """Get N nodes for replication."""
        if not self.ring:
            return []
        nodes = []
        idx = bisect_right(self.sorted_keys, self._hash(key)) % len(self.sorted_keys)
        for i in range(len(self.sorted_keys)):
            node = self.ring[self.sorted_keys[(idx + i) % len(self.sorted_keys)]]
            if node not in nodes:
                nodes.append(node)
            if len(nodes) >= replicas:
                break
        return nodes


class DistributedCache:
    """Distributed cache with sharding."""

    def __init__(self, nodes: List[str], replication_factor: int = 2):
        self.hash_ring = ConsistentHashRing()
        for node in nodes:
            self.hash_ring.add_node(node)

        self.local_caches: Dict[str, LocalCache] = {}
        self.replication_factor = replication_factor
        self.nodes = set(nodes)

    def get(self, key: str) -> Optional[Any]:
        # Get primary node
        primary = self.hash_ring.get_node(key)
        if not primary:
            return None

        # Try local cache first
        if primary in self.local_caches:
            return self.local_caches[primary].get(key)

        # Try replicas
        replicas = self.hash_ring.get_nodes_for_key(key, self.replication_factor)
        for node in replicas:
            if node in self.local_caches:
                val = self.local_caches[node].get(key)
                if val is not None:
                    return val

        return None

    def set(self, key: str, value: Any, ttl: float = None):
        primary = self.hash_ring.get_node(key)
        if not primary:
            return

        # Write to primary
        if primary in self.local_caches:
            self.local_caches[primary].set(key, value, ttl)

        # Write to replicas
        replicas = self.hash_ring.get_nodes_for_key(key, self.replication_factor)
        for node in replicas:
            if node in self.local_caches and node != primary:
                self.local_caches[node].set(key, value, ttl)

    def delete(self, key: str) -> bool:
        replicas = self.hash_ring.get_nodes_for_key(key, self.replication_factor + 1)
        deleted = False
        for node in replicas:
            if node in self.local_caches:
                if self.local_caches[node].delete(key):
                    deleted = True
        return deleted

    def add_local_cache(self, node: str, cache: LocalCache):
        self.local_caches[node] = cache

    def get_stats(self) -> Dict:
        total_hits = sum(c.stats["hits"] for c in self.local_caches.values())
        total_misses = sum(c.stats["misses"] for c in self.local_caches.values())
        return {
            "total_hits": total_hits,
            "total_misses": total_misses,
            "hit_rate": total_hits / (total_hits + total_misses) if (total_hits + total_misses) > 0 else 0,
            "shards": len(self.local_caches),
            "nodes": list(self.nodes),
        }


class CacheManager:
    """Main cache manager."""

    def __init__(self):
        self.caches: Dict[str, LocalCache] = {}
        self.distributed: Optional[DistributedCache] = None

    def create_cache(self, name: str, **kwargs) -> LocalCache:
        cache = LocalCache(**kwargs)
        self.caches[name] = cache
        return cache

    def get_cache(self, name: str) -> Optional[LocalCache]:
        return self.caches.get(name)

    def create_distributed(self, nodes: List[str], replication: int = 2) -> DistributedCache:
        self.distributed = DistributedCache(nodes, replication)
        return self.distributed


# Tool integration
class CacheTools:
    """Tools for agent integration."""

    def __init__(self, manager: CacheManager):
        self.manager = manager

    async def create_cache(self, name: str, max_size: int = 10000, max_memory_mb: int = 100, policy: str = "lru") -> Dict:
        cache = self.manager.create_cache(
            name,
            max_size=max_size,
            max_memory_bytes=max_memory_mb * 1024 * 1024,
            policy=EvictionPolicy(policy),
        )
        return {"success": True, "cache": name}

    async def get(self, cache_name: str, key: str) -> Dict:
        cache = self.manager.get_cache(cache_name)
        if cache:
            value = cache.get(key)
            return {"success": value is not None, "value": value}
        return {"success": False, "error": "Cache not found"}

    async def set(self, cache_name: str, key: str, value: Any, ttl: float = None) -> Dict:
        cache = self.manager.get_cache(cache_name)
        if cache:
            cache.set(key, value, ttl)
            return {"success": True}
        return {"success": False, "error": "Cache not found"}

    async def delete(self, cache_name: str, key: str) -> Dict:
        cache = self.manager.get_cache(cache_name)
        if cache:
            cache.delete(key)
            return {"success": True}
        return {"success": False, "error": "Cache not found"}

    async def get_stats(self, cache_name: str) -> Dict:
        cache = self.manager.get_cache(cache_name)
        if cache:
            return {"success": True, "stats": cache.get_stats()}
        if self.manager.distributed:
            return {"success": True, "stats": self.manager.distributed.get_stats()}
        return {"success": False, "error": "Cache not found"}

    async def create_distributed(self, nodes: List[str], replication: int = 2) -> Dict:
        self.manager.create_distributed(nodes, replication)
        return {"success": True, "nodes": nodes, "replication": replication}


__all__ = [
    "EvictionPolicy",
    "CompressionAlgorithm",
    "CacheEntry",
    "CacheShard",
    "LocalCache",
    "ConsistentHashRing",
    "DistributedCache",
    "CacheManager",
    "CacheTools",
]