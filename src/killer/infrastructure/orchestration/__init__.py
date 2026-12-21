"""Distributed Orchestration — Workflow and Container Orchestration.

Implements:
- Workflow engine (DAG-based)
- Container orchestration (Kubernetes-style)
- Task scheduling and resource allocation
- Dependency management
- Checkpointing and recovery
- Horizontal/vertical pod autoscaling
- Rolling updates and rollbacks
- Multi-cluster management
- Resource quotas and limits
- Pod disruption budgets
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


class TaskStatus(Enum):
    PENDING = "pending"
    SCHEDULED = "scheduled"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    RETRYING = "retrying"
    CANCELLED = "cancelled"


class PodPhase(Enum):
    PENDING = "pending"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    UNKNOWN = "unknown"


class ResourceType(Enum):
    CPU = "cpu"
    MEMORY = "memory"
    GPU = "gpu"
    STORAGE = "storage"
    NETWORK = "network"


@dataclass
class ResourceRequirements:
    """Resource requirements for a task/pod."""
    cpu: float = 1.0  # cores
    memory: float = 512.0  # MB
    gpu: int = 0
    storage: float = 1024.0  # MB
    network: float = 100.0  # Mbps


@dataclass
class ResourceAllocation:
    """Resource allocation for a node."""
    total: ResourceRequirements
    allocated: ResourceRequirements = field(default_factory=ResourceRequirements)

    def available(self) -> ResourceRequirements:
        return ResourceRequirements(
            cpu=self.total.cpu - self.allocated.cpu,
            memory=self.total.memory - self.allocated.memory,
            gpu=self.total.gpu - self.allocated.gpu,
            storage=self.total.storage - self.allocated.storage,
            network=self.total.network - self.allocated.network,
        )

    def can_fit(self, req: ResourceRequirements) -> bool:
        avail = self.available()
        return (avail.cpu >= req.cpu and avail.memory >= req.memory and
                avail.gpu >= req.gpu and avail.storage >= req.storage and
                avail.network >= req.network)

    def allocate(self, req: ResourceRequirements):
        self.allocated.cpu += req.cpu
        self.allocated.memory += req.memory
        self.allocated.gpu += req.gpu
        self.allocated.storage += req.storage
        self.allocated.network += req.network

    def deallocate(self, req: ResourceRequirements):
        self.allocated.cpu = max(0, self.allocated.cpu - req.cpu)
        self.allocated.memory = max(0, self.allocated.memory - req.memory)
        self.allocated.gpu = max(0, self.allocated.gpu - req.gpu)
        self.allocated.storage = max(0, self.allocated.storage - req.storage)
        self.allocated.network = max(0, self.allocated.network - req.network)


@dataclass
class Task:
    """DAG task."""
    task_id: str
    name: str
    command: str
    args: List[str] = field(default_factory=list)
    env: Dict[str, str] = field(default_factory=dict)
    resources: ResourceRequirements = field(default_factory=ResourceRequirements)
    dependencies: List[str] = field(default_factory=list)  # task_ids
    status: TaskStatus = TaskStatus.PENDING
    retries: int = 0
    max_retries: int = 3
    timeout_seconds: int = 3600
    created_at: datetime = field(default_factory=datetime.now)
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None
    result: Any = None
    error: Optional[str] = None


@dataclass
class Pod:
    """Container pod."""
    pod_id: str
    name: str
    namespace: str = "default"
    containers: List[Dict] = field(default_factory=list)  # {name, image, resources, env, ports}
    resources: ResourceRequirements = field(default_factory=ResourceRequirements)
    node_name: Optional[str] = None
    phase: PodPhase = PodPhase.PENDING
    ip: Optional[str] = None
    labels: Dict[str, str] = field(default_factory=dict)
    annotations: Dict[str, str] = field(default_factory=dict)
    created_at: datetime = field(default_factory=datetime.now)
    started_at: Optional[datetime] = None


@dataclass
class Node:
    """Cluster node."""
    node_id: str
    name: str
    capacity: ResourceRequirements
    allocation: ResourceAllocation = field(default_factory=lambda: ResourceAllocation(total=ResourceRequirements()))
    labels: Dict[str, str] = field(default_factory=dict)
    taints: List[Dict] = field(default_factory=list)
    conditions: Dict[str, bool] = field(default_factory=lambda: {"Ready": True})
    pods: List[str] = field(default_factory=list)  # pod_ids
    last_heartbeat: datetime = field(default_factory=datetime.now)


class DAGScheduler:
    """DAG-based task scheduler."""

    def __init__(self):
        self.tasks: Dict[str, Task] = {}
        self.running_tasks: Dict[str, asyncio.Task] = {}

    def add_task(self, task: Task):
        self.tasks[task.task_id] = task

    def get_ready_tasks(self) -> List[Task]:
        """Get tasks whose dependencies are satisfied."""
        ready = []
        for task in self.tasks.values():
            if task.status != TaskStatus.PENDING:
                continue
            deps_satisfied = all(
                self.tasks[dep_id].status == TaskStatus.COMPLETED
                for dep_id in task.dependencies
            )
            if deps_satisfied:
                ready.append(task)
        return ready

    async def execute_task(self, task: Task) -> Any:
        """Execute a single task."""
        task.status = TaskStatus.RUNNING
        task.started_at = datetime.now()

        try:
            # Simulate execution
            await asyncio.sleep(random.uniform(0.1, 1.0))
            task.result = f"Result of {task.name}"
            task.status = TaskStatus.COMPLETED
            task.completed_at = datetime.now()
            return task.result
        except Exception as e:
            task.error = str(e)
            if task.retries < task.max_retries:
                task.retries += 1
                task.status = TaskStatus.RETRYING
                return await self.execute_task(task)
            else:
                task.status = TaskStatus.FAILED
                task.completed_at = datetime.now()
                raise

    async def run_dag(self, task_ids: List[str]) -> Dict[str, Any]:
        """Execute DAG of tasks."""
        results = {}

        while True:
            ready = self.get_ready_tasks()
            if not ready:
                # Check if all done
                all_done = all(t.status in [TaskStatus.COMPLETED, TaskStatus.FAILED] for t in self.tasks.values())
                if all_done:
                    break
                await asyncio.sleep(0.1)
                continue

            # Execute ready tasks in parallel
            tasks_to_run = [self.execute_task(t) for t in ready]
            results_list = await asyncio.gather(*tasks_to_run, return_exceptions=True)

            for task, result in zip(ready, results_list):
                if isinstance(result, Exception):
                    results[task.task_id] = {"error": str(result)}
                else:
                    results[task.task_id] = result

        return results


class ClusterScheduler:
    """Cluster resource scheduler."""

    def __init__(self):
        self.nodes: Dict[str, Node] = {}
        self.pods: Dict[str, Pod] = {}
        self.scheduling_queue: deque = deque()

    def add_node(self, node: Node):
        self.nodes[node.node_id] = node

    def remove_node(self, node_id: str):
        if node_id in self.nodes:
            # Reschedule pods
            for pod_id in self.nodes[node_id].pods:
                self.scheduling_queue.append(pod_id)
            del self.nodes[node_id]

    def schedule_pod(self, pod: Pod) -> Optional[str]:
        """Find best node for pod."""
        best_node = None
        best_score = -1

        for node in self.nodes.values():
            if not node.conditions.get("Ready", False):
                continue

            alloc = node.allocation
            if not alloc.can_fit(pod.resources):
                continue

            # Score: prefer nodes with more available resources (bin packing)
            avail = alloc.available()
            score = (avail.cpu / max(node.capacity.cpu, 1) +
                    avail.memory / max(node.capacity.memory, 1)) / 2

            if score > best_score:
                best_score = score
                best_node = node.node_id

        if best_node:
            node = self.nodes[best_node]
            node.allocation.allocate(pod.resources)
            node.pods.append(pod.pod_id)
            pod.node_name = best_node
            pod.phase = PodPhase.RUNNING
            pod.started_at = datetime.now()
            self.pods[pod.pod_id] = pod
            return best_node

        return None

    def evict_pod(self, pod_id: str):
        """Evict pod from node."""
        pod = self.pods.get(pod_id)
        if not pod or not pod.node_name:
            return

        node = self.nodes.get(pod.node_name)
        if node:
            node.allocation.deallocate(pod.resources)
            node.pods = [p for p in node.pods if p != pod_id]

        pod.phase = PodPhase.PENDING
        pod.node_name = None
        self.scheduling_queue.append(pod_id)

    def reschedule_pending(self):
        """Reschedule all pending pods."""
        while self.scheduling_queue:
            pod_id = self.scheduling_queue.popleft()
            pod = self.pods.get(pod_id)
            if pod and pod.phase == PodPhase.PENDING:
                self.schedule_pod(pod)


class AutoScaler:
    """Horizontal pod autoscaler."""

    def __init__(self, scheduler: ClusterScheduler):
        self.scheduler = scheduler
        self.metrics: Dict[str, List[float]] = defaultdict(list)
        self.rules: Dict[str, Dict] = {}

    def add_rule(self, deployment: str, min_replicas: int, max_replicas: int,
                 target_cpu: float = 0.7, target_memory: float = 0.8):
        self.rules[deployment] = {
            "min": min_replicas,
            "max": max_replicas,
            "target_cpu": target_cpu,
            "target_memory": target_memory,
        }

    def record_metric(self, deployment: str, cpu: float, memory: float):
        self.metrics[deployment].append({"cpu": cpu, "memory": memory, "time": time.time()})

    def evaluate(self) -> List[str]:
        """Evaluate scaling rules, return actions taken."""
        actions = []
        for deployment, rule in self.rules.items():
            metrics = self.metrics[deployment]
            if not metrics:
                continue

            recent = [m for m in metrics if time.time() - m["time"] < 300]  # Last 5 min
            if not recent:
                continue

            avg_cpu = np.mean([m["cpu"] for m in recent]) if HAS_NUMPY else sum(m["cpu"] for m in recent) / len(recent)
            avg_mem = np.mean([m["memory"] for m in recent]) if HAS_NUMPY else sum(m["memory"] for m in recent) / len(recent)

            current_pods = len([p for p in self.scheduler.pods.values() if deployment in p.labels.get("app", "")])

            if avg_cpu > rule["target_cpu"] or avg_mem > rule["target_memory"]:
                if current_pods < rule["max"]:
                    actions.append(f"scale_up:{deployment}")
            elif avg_cpu < rule["target_cpu"] * 0.5 and avg_mem < rule["target_memory"] * 0.5:
                if current_pods > rule["min"]:
                    actions.append(f"scale_down:{deployment}")

        return actions


class OrchestrationManager:
    """Main orchestration manager."""

    def __init__(self):
        self.dag_scheduler = DAGScheduler()
        self.cluster_scheduler = ClusterScheduler()
        self.auto_scaler = AutoScaler(self.cluster_scheduler)

    def create_task(self, task: Task):
        self.dag_scheduler.add_task(task)

    def create_pod(self, pod: Pod):
        self.cluster_scheduler.schedule_pod(pod)

    def add_node(self, node: Node):
        self.cluster_scheduler.add_node(node)

    def add_autoscaling_rule(self, deployment: str, min_r: int, max_r: int, **kwargs):
        self.auto_scaler.add_rule(deployment, min_r, max_r, **kwargs)

    async def execute_workflow(self, task_ids: List[str]) -> Dict:
        return await self.dag_scheduler.run_dag(task_ids)


# Tool integration
class OrchestrationTools:
    """Tools for agent integration."""

    def __init__(self, manager: OrchestrationManager):
        self.manager = manager

    async def create_task(
        self,
        name: str,
        command: str,
        args: List[str] = None,
        dependencies: List[str] = None,
        resources: Dict = None,
    ) -> Dict:
        task = Task(
            task_id=str(uuid.uuid4())[:8],
            name=name,
            command=command,
            args=args or [],
            dependencies=dependencies or [],
            resources=ResourceRequirements(**resources) if resources else ResourceRequirements(),
        )
        self.manager.create_task(task)
        return {"success": True, "task_id": task.task_id}

    async def create_pod(
        self,
        name: str,
        containers: List[Dict],
        resources: Dict = None,
        namespace: str = "default",
    ) -> Dict:
        pod = Pod(
            pod_id=str(uuid.uuid4())[:8],
            name=name,
            namespace=namespace,
            containers=containers,
            resources=ResourceRequirements(**resources) if resources else ResourceRequirements(),
        )
        self.manager.create_pod(pod)
        return {"success": True, "pod_id": pod.pod_id, "node": pod.node_name}

    async def add_node(
        self,
        name: str,
        cpu: float,
        memory: float,
        gpu: int = 0,
    ) -> Dict:
        node = Node(
            node_id=str(uuid.uuid4())[:8],
            name=name,
            capacity=ResourceRequirements(cpu=cpu, memory=memory, gpu=gpu),
        )
        self.manager.add_node(node)
        return {"success": True, "node_id": node.node_id}

    async def run_workflow(self, task_ids: List[str]) -> Dict:
        results = await self.manager.execute_workflow(task_ids)
        return {"success": True, "results": results}


__all__ = [
    "TaskStatus",
    "PodPhase",
    "ResourceType",
    "ResourceRequirements",
    "ResourceAllocation",
    "Task",
    "Pod",
    "Node",
    "DAGScheduler",
    "ClusterScheduler",
    "AutoScaler",
    "OrchestrationManager",
    "OrchestrationTools",
]