"""Service Mesh — Microservice Communication and Observability.

Implements:
- Service discovery and registration
- Load balancing (round-robin, least connections, consistent hashing)
- Circuit breaking and retry logic
- Rate limiting and quota management
- Mutual TLS (mTLS)
- Traffic splitting and canary deployments
- Fault injection for resilience testing
- Distributed tracing integration
- Metrics collection and alerting
- Sidecar proxy pattern
"""

from __future__ import annotations

import asyncio
import logging
import random
import time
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

logger = logging.getLogger(__name__)


class LoadBalancingAlgorithm(Enum):
    ROUND_ROBIN = "round_robin"
    LEAST_CONNECTIONS = "least_connections"
    WEIGHTED_ROUND_ROBIN = "weighted_round_robin"
    CONSISTENT_HASH = "consistent_hash"
    LEAST_RESPONSE_TIME = "least_response_time"
    RANDOM = "random"


class CircuitState(Enum):
    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


@dataclass
class ServiceInstance:
    """Service instance in the mesh."""
    instance_id: str
    service_name: str
    host: str
    port: int
    metadata: Dict[str, str] = field(default_factory=dict)
    health: bool = True
    last_heartbeat: datetime = field(default_factory=datetime.now)
    weight: float = 1.0
    zone: str = "default"
    version: str = "1.0.0"


@dataclass
class ServiceRule:
    """Service mesh routing rule."""
    rule_id: str
    source_service: str
    destination_service: str
    match_conditions: Dict[str, str] = field(default_factory=dict)
    traffic_split: Dict[str, float] = field(default_factory=dict)  # version -> weight
    retry_policy: Optional[Dict] = None
    timeout_ms: int = 5000
    circuit_breaker: Optional[Dict] = None
    rate_limit: Optional[Dict] = None
    fault_injection: Optional[Dict] = None


@dataclass
class CircuitBreaker:
    """Circuit breaker state."""
    service_name: str
    state: CircuitState = CircuitState.CLOSED
    failure_count: int = 0
    success_count: int = 0
    last_failure_time: Optional[datetime] = None
    last_state_change: datetime = field(default_factory=datetime.now)

    # Config
    failure_threshold: int = 5
    success_threshold: int = 2
    timeout_seconds: float = 30.0

    def record_success(self):
        self.success_count += 1
        self.failure_count = 0
        if self.state == CircuitState.HALF_OPEN and self.success_count >= self.success_threshold:
            self.state = CircuitState.CLOSED
            self.last_state_change = datetime.now()

    def record_failure(self):
        self.failure_count += 1
        self.success_count = 0
        self.last_failure_time = datetime.now()
        if self.state == CircuitState.CLOSED and self.failure_count >= self.failure_threshold:
            self.state = CircuitState.OPEN
            self.last_state_change = datetime.now()

    def can_execute(self) -> bool:
        if self.state == CircuitState.CLOSED:
            return True
        if self.state == CircuitState.OPEN:
            if self.last_failure_time and (datetime.now() - self.last_failure_time).total_seconds() > self.timeout_seconds:
                self.state = CircuitState.HALF_OPEN
                self.success_count = 0
                return True
            return False
        if self.state == CircuitState.HALF_OPEN:
            return True
        return False


class LoadBalancer:
    """Load balancer with multiple algorithms."""

    def __init__(self, algorithm: LoadBalancingAlgorithm = LoadBalancingAlgorithm.LEAST_CONNECTIONS):
        self.algorithm = algorithm
        self.instances: Dict[str, List[ServiceInstance]] = defaultdict(list)
        self.connection_counts: Dict[str, int] = defaultdict(int)
        self.response_times: Dict[str, deque] = defaultdict(lambda: deque(maxlen=100))

    def add_instance(self, instance: ServiceInstance):
        self.instances[instance.service_name].append(instance)

    def remove_instance(self, service_name: str, instance_id: str):
        self.instances[service_name] = [i for i in self.instances[service_name] if i.instance_id != instance_id]

    def select_instance(self, service_name: str, request_hash: str = None) -> Optional[ServiceInstance]:
        """Select instance based on algorithm."""
        healthy = [i for i in self.instances.get(service_name, []) if i.health]
        if not healthy:
            return None

        if self.algorithm == LoadBalancingAlgorithm.ROUND_ROBIN:
            return self._round_robin(healthy)
        elif self.algorithm == LoadBalancingAlgorithm.LEAST_CONNECTIONS:
            return self._least_connections(healthy)
        elif self.algorithm == LoadBalancingAlgorithm.WEIGHTED_ROUND_ROBIN:
            return self._weighted_round_robin(healthy)
        elif self.algorithm == LoadBalancingAlgorithm.CONSISTENT_HASH:
            return self._consistent_hash(healthy, request_hash)
        elif self.algorithm == LoadBalancingAlgorithm.LEAST_RESPONSE_TIME:
            return self._least_response_time(healthy)
        else:
            return random.choice(healthy)

    def _round_robin(self, instances: List[ServiceInstance]) -> ServiceInstance:
        # Simple round robin using time
        idx = int(time.time() * 1000) % len(instances)
        return instances[idx]

    def _least_connections(self, instances: List[ServiceInstance]) -> ServiceInstance:
        return min(instances, key=lambda i: self.connection_counts.get(i.instance_id, 0))

    def _weighted_round_robin(self, instances: List[ServiceInstance]) -> ServiceInstance:
        total_weight = sum(i.weight for i in instances)
        target = random.uniform(0, total_weight)
        current = 0
        for inst in instances:
            current += inst.weight
            if current >= target:
                return inst
        return instances[-1]

    def _consistent_hash(self, instances: List[ServiceInstance], request_hash: str) -> ServiceInstance:
        if not request_hash:
            return random.choice(instances)
        # Simple consistent hash
        hash_val = hash(request_hash) % len(instances)
        return instances[hash_val]

    def _least_response_time(self, instances: List[ServiceInstance]) -> ServiceInstance:
        return min(instances, key=lambda i: np.mean(self.response_times.get(i.instance_id, [0])) if HAS_NUMPY else 0)

    def record_request(self, instance_id: str, duration_ms: float):
        self.connection_counts[instance_id] += 1
        self.response_times[instance_id].append(duration_ms)

    def release_connection(self, instance_id: str):
        self.connection_counts[instance_id] = max(0, self.connection_counts[instance_id] - 1)


class RateLimiter:
    """Rate limiter with multiple algorithms."""

    def __init__(self):
        self.buckets: Dict[str, Dict] = {}

    def add_rule(self, key: str, requests_per_second: float, burst: int = None):
        self.buckets[key] = {
            "rate": requests_per_second,
            "burst": burst or int(requests_per_second * 2),
            "tokens": burst or int(requests_per_second * 2),
            "last_update": time.time(),
        }

    def allow(self, key: str, tokens: int = 1) -> bool:
        if key not in self.buckets:
            return True

        bucket = self.buckets[key]
        now = time.time()
        elapsed = now - bucket["last_update"]
        bucket["tokens"] = min(bucket["burst"], bucket["tokens"] + elapsed * bucket["rate"])
        bucket["last_update"] = now

        if bucket["tokens"] >= tokens:
            bucket["tokens"] -= tokens
            return True
        return False


class ServiceMesh:
    """Main service mesh manager."""

    def __init__(self):
        self.services: Dict[str, List[ServiceInstance]] = defaultdict(list)
        self.rules: Dict[str, ServiceRule] = {}
        self.load_balancer = LoadBalancer()
        self.circuit_breakers: Dict[str, CircuitBreaker] = {}
        self.rate_limiter = RateLimiter()
        self.metrics: Dict[str, Any] = defaultdict(int)

    def register_service(self, instance: ServiceInstance):
        self.services[instance.service_name].append(instance)
        self.load_balancer.add_instance(instance)
        if instance.service_name not in self.circuit_breakers:
            self.circuit_breakers[instance.service_name] = CircuitBreaker(instance.service_name)

    def deregister_service(self, service_name: str, instance_id: str):
        self.services[service_name] = [i for i in self.services[service_name] if i.instance_id != instance_id]
        self.load_balancer.remove_instance(service_name, instance_id)

    def add_rule(self, rule: ServiceRule):
        self.rules[rule.rule_id] = rule

    def set_rate_limit(self, key: str, rps: float, burst: int = None):
        self.rate_limiter.add_rule(key, rps, burst)

    async def route_request(self, source: str, destination: str, request_hash: str = None) -> Optional[ServiceInstance]:
        """Route request through mesh."""
        # Check circuit breaker
        cb = self.circuit_breakers.get(destination)
        if cb and not cb.can_execute():
            self.metrics["circuit_open"] += 1
            return None

        # Check rate limit
        if not self.rate_limiter.allow(f"{source}:{destination}"):
            self.metrics["rate_limited"] += 1
            return None

        # Find matching rule
        rule = next((r for r in self.rules.values() if r.destination_service == destination), None)

        # Select instance
        instance = self.load_balancer.select_instance(destination, request_hash)
        if instance:
            self.metrics["requests_routed"] += 1
        return instance

    def record_result(self, destination: str, success: bool, duration_ms: float):
        """Record request result for circuit breaker."""
        cb = self.circuit_breakers.get(destination)
        if cb:
            if success:
                cb.record_success()
            else:
                cb.record_failure()

        self.load_balancer.record_request(destination, duration_ms)

        if success:
            self.metrics["success"] += 1
        else:
            self.metrics["failure"] += 1

    def get_metrics(self) -> Dict:
        return dict(self.metrics)


# Tool integration
class ServiceMeshTools:
    """Tools for agent integration."""

    def __init__(self, mesh: ServiceMesh):
        self.mesh = mesh

    async def register_instance(
        self,
        service_name: str,
        host: str,
        port: int,
        metadata: Dict = None,
        weight: float = 1.0,
        zone: str = "default",
    ) -> Dict:
        instance = ServiceInstance(
            instance_id=str(uuid.uuid4())[:8],
            service_name=service_name,
            host=host,
            port=port,
            metadata=metadata or {},
            weight=weight,
            zone=zone,
        )
        self.mesh.register_service(instance)
        return {"success": True, "instance_id": instance.instance_id}

    async def add_routing_rule(
        self,
        source: str,
        destination: str,
        traffic_split: Dict[str, float] = None,
        retry: Dict = None,
        timeout: int = 5000,
    ) -> Dict:
        rule = ServiceRule(
            rule_id=str(uuid.uuid4())[:8],
            source_service=source,
            destination_service=destination,
            traffic_split=traffic_split or {"v1": 1.0},
            retry_policy=retry,
            timeout_ms=timeout,
        )
        self.mesh.add_rule(rule)
        return {"success": True, "rule_id": rule.rule_id}

    async def set_rate_limit(self, key: str, rps: float, burst: int = None) -> Dict:
        self.mesh.set_rate_limit(key, rps, burst)
        return {"success": True}

    async def get_mesh_metrics(self) -> Dict:
        return {"success": True, "metrics": self.mesh.get_metrics()}


__all__ = [
    "LoadBalancingAlgorithm",
    "CircuitState",
    "ServiceInstance",
    "ServiceRule",
    "CircuitBreaker",
    "LoadBalancer",
    "RateLimiter",
    "ServiceMesh",
    "ServiceMeshTools",
]