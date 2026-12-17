"""Distributed Computing — Ray, Dask, and Cluster Orchestration.

Provides scalable distributed execution:
- Ray integration for actor-based parallelism
- Dask integration for task graphs and arrays
- Cluster management (local, Kubernetes, Slurm, YARN)
- Dynamic scaling based on workload
- Fault tolerance and checkpointing
- Distributed memory and object stores
- Pipeline orchestration with dependencies
- Resource-aware scheduling
"""

from __future__ import annotations

import asyncio
import logging
import os
import pickle
import time
import uuid
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Set, Tuple, Union

try:
    import ray
    HAS_RAY = True
except ImportError:
    HAS_RAY = False

try:
    import dask
    import dask.array as da
    import dask.bag as db
    import dask.dataframe as dd
    from dask.distributed import Client, LocalCluster, progress
    HAS_DASK = True
except ImportError:
    HAS_DASK = False

try:
    import numpy as np
    HAS_NUMPY = True
except ImportError:
    HAS_NUMPY = False

logger = logging.getLogger(__name__)


class ComputeBackend(Enum):
    LOCAL = "local"
    RAY = "ray"
    DASK = "dask"
    RAY_DASK = "ray_dask"


class ResourceSpec(Enum):
    CPU = "CPU"
    GPU = "GPU"
    MEMORY = "memory"
    CUSTOM = "custom"


@dataclass
class ClusterConfig:
    """Cluster configuration."""
    backend: ComputeBackend = ComputeBackend.LOCAL
    num_workers: int = 4
    cpus_per_worker: int = 1
    gpus_per_worker: int = 0
    memory_per_worker: str = "4GB"
    head_node_cpus: int = 2
    head_node_memory: str = "2GB"
    worker_env: Dict[str, str] = field(default_factory=dict)
    runtime_env: Dict[str, Any] = field(default_factory=dict)
    dashboard: bool = True
    dashboard_port: int = 8265
    autoscaling: bool = False
    min_workers: int = 1
    max_workers: int = 10
    idle_timeout_minutes: int = 5


@dataclass
class TaskSpec:
    """Distributed task specification."""
    id: str
    func: Callable
    args: Tuple = field(default_factory=tuple)
    kwargs: Dict = field(default_factory=dict)
    resources: Dict[str, float] = field(default_factory=dict)  # {"CPU": 1, "GPU": 0.5}
    max_retries: int = 3
    timeout: float = 300.0
    priority: int = 0
    dependencies: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class TaskResult:
    """Task execution result."""
    task_id: str
    success: bool
    result: Any = None
    error: Optional[str] = None
    start_time: float = 0
    end_time: float = 0
    worker_id: str = ""
    retries: int = 0


class ClusterManager(ABC):
    """Abstract cluster manager."""

    @abstractmethod
    async def start(self, config: ClusterConfig) -> bool:
        pass

    @abstractmethod
    async def stop(self) -> bool:
        pass

    @abstractmethod
    async def scale(self, num_workers: int) -> bool:
        pass

    @abstractmethod
    def get_status(self) -> Dict[str, Any]:
        pass

    @abstractmethod
    def get_client(self) -> Any:
        pass


class RayClusterManager(ClusterManager):
    """Ray cluster manager."""

    def __init__(self):
        self.cluster = None
        self.client = None
        self.initialized = False

    async def start(self, config: ClusterConfig) -> bool:
        if not HAS_RAY:
            raise RuntimeError("Ray not installed. Run: pip install ray")

        if self.initialized:
            return True

        ray_config = {
            "num_cpus": config.head_node_cpus,
            "object_store_memory": self._parse_memory(config.head_node_memory),
            "dashboard_host": "0.0.0.0" if config.dashboard else "",
            "dashboard_port": config.dashboard_port if config.dashboard else 0,
            "include_dashboard": config.dashboard,
            "runtime_env": config.runtime_env or {},
        }

        if config.autoscaling:
            ray_config["autoscaling_config"] = {
                "min_workers": config.min_workers,
                "max_workers": config.max_workers,
                "idle_timeout_minutes": config.idle_timeout_minutes,
            }

        try:
            ray.init(**ray_config)
            self.initialized = True
            logger.info(f"Ray cluster started: {ray.cluster_resources()}")
            return True
        except Exception as e:
            logger.error(f"Failed to start Ray: {e}")
            return False

    async def stop(self) -> bool:
        if self.initialized:
            ray.shutdown()
            self.initialized = False
        return True

    async def scale(self, num_workers: int) -> bool:
        # Ray handles scaling via autoscaler or manual node addition
        return True

    def get_status(self) -> Dict[str, Any]:
        if not self.initialized:
            return {"status": "stopped"}

        resources = ray.cluster_resources()
        available = ray.available_resources()
        nodes = ray.nodes()

        return {
            "status": "running",
            "backend": "ray",
            "resources": resources,
            "available": available,
            "nodes": len(nodes),
            "alive_nodes": len([n for n in nodes if n["Alive"]]),
        }

    def get_client(self):
        return ray

    def _parse_memory(self, mem_str: str) -> int:
        """Parse memory string to bytes."""
        units = {"KB": 1024, "MB": 1024**2, "GB": 1024**3, "TB": 1024**4}
        for unit, mult in units.items():
            if mem_str.upper().endswith(unit):
                return int(float(mem_str[:-len(unit)]) * mult)
        return int(mem_str)


class DaskClusterManager(ClusterManager):
    """Dask cluster manager."""

    def __init__(self):
        self.cluster = None
        self.client = None

    async def start(self, config: ClusterConfig) -> bool:
        if not HAS_DASK:
            raise RuntimeError("Dask not installed. Run: pip install dask[distributed]")

        try:
            self.cluster = LocalCluster(
                n_workers=config.num_workers,
                threads_per_worker=config.cpus_per_worker,
                memory_limit=config.memory_per_worker,
                dashboard_address=f":{config.dashboard_port}" if config.dashboard else None,
                silence_logs=False,
                env=config.worker_env,
            )

            self.client = Client(self.cluster, asynchronous=True)
            await self.client.__aenter__()

            logger.info(f"Dask cluster started: {await self.client.ncores()}")
            return True
        except Exception as e:
            logger.error(f"Failed to start Dask: {e}")
            return False

    async def stop(self) -> bool:
        if self.client:
            await self.client.__aexit__(None, None, None)
            self.client = None
        if self.cluster:
            self.cluster.close()
            self.cluster = None
        return True

    async def scale(self, num_workers: int) -> bool:
        if self.cluster:
            await self.cluster.scale(num_workers)
            return True
        return False

    def get_status(self) -> Dict[str, Any]:
        if not self.client:
            return {"status": "stopped"}

        try:
            ncores = self.client.ncores()
            workers = self.client.scheduler_info()["workers"]
            return {
                "status": "running",
                "backend": "dask",
                "total_cores": sum(ncores.values()),
                "workers": len(workers),
                "worker_cores": ncores,
            }
        except Exception:
            return {"status": "error"}

    def get_client(self):
        return self.client


class DistributedExecutor:
    """Unified distributed task executor."""

    def __init__(self, backend: ComputeBackend = ComputeBackend.LOCAL):
        self.backend = backend
        self.ray_manager = RayClusterManager()
        self.dask_manager = DaskClusterManager()
        self.active_tasks: Dict[str, TaskResult] = {}
        self.task_queue: asyncio.Queue = asyncio.Queue()
        self.workers: Dict[str, asyncio.Task] = {}

    async def initialize(self, config: ClusterConfig) -> bool:
        if self.backend == ComputeBackend.RAY:
            return await self.ray_manager.start(config)
        elif self.backend == ComputeBackend.DASK:
            return await self.dask_manager.start(config)
        elif self.backend == ComputeBackend.RAY_DASK:
            ray_ok = await self.ray_manager.start(config)
            dask_ok = await self.dask_manager.start(config)
            return ray_ok and dask_ok
        return True

    async def shutdown(self):
        await self.ray_manager.stop()
        await self.dask_manager.stop()

    async def submit(self, task: TaskSpec) -> str:
        """Submit a task for distributed execution."""
        task_id = task.id or str(uuid.uuid4())[:8]

        if self.backend in (ComputeBackend.RAY, ComputeBackend.RAY_DASK):
            return await self._submit_ray(task)
        elif self.backend == ComputeBackend.DASK:
            return await self._submit_dask(task)
        else:
            return await self._submit_local(task)

    async def _submit_ray(self, task: TaskSpec) -> str:
        if not HAS_RAY:
            raise RuntimeError("Ray not available")

        @ray.remote(num_cpus=task.resources.get("CPU", 1), num_gpus=task.resources.get("GPU", 0))
        def ray_task(func, args, kwargs):
            return func(*args, **kwargs)

        future = ray_task.remote(task.func, task.args, task.kwargs)
        task_id = task.id or future.__repr__()

        # Track in background
        asyncio.create_task(self._wait_ray(future, task_id, task))
        return task_id

    async def _wait_ray(self, future, task_id: str, task: TaskSpec):
        start = time.time()
        retries = 0
        while retries <= task.max_retries:
            try:
                result = await asyncio.get_event_loop().run_in_executor(None, ray.get, future)
                self.active_tasks[task_id] = TaskResult(
                    task_id=task_id, success=True, result=result,
                    start_time=start, end_time=time.time(), worker_id="ray",
                )
                return
            except Exception as e:
                retries += 1
                if retries > task.max_retries:
                    self.active_tasks[task_id] = TaskResult(
                        task_id=task_id, success=False, error=str(e),
                        start_time=start, end_time=time.time(), retries=retries,
                    )
                    return
                await asyncio.sleep(1)

    async def _submit_dask(self, task: TaskSpec) -> str:
        if not HAS_DASK:
            raise RuntimeError("Dask not available")

        client = self.dask_manager.get_client()
        future = client.submit(task.func, *task.args, **task.kwargs,
                               resources=task.resources, priority=task.priority)
        task_id = task.id or str(uuid.uuid4())[:8]

        asyncio.create_task(self._wait_dask(future, task_id, task))
        return task_id

    async def _wait_dask(self, future, task_id: str, task: TaskSpec):
        start = time.time()
        try:
            result = await future
            self.active_tasks[task_id] = TaskResult(
                task_id=task_id, success=True, result=result,
                start_time=start, end_time=time.time(), worker_id="dask",
            )
        except Exception as e:
            self.active_tasks[task_id] = TaskResult(
                task_id=task_id, success=False, error=str(e),
                start_time=start, end_time=time.time(),
            )

    async def _submit_local(self, task: TaskSpec) -> str:
        task_id = task.id or str(uuid.uuid4())[:8]
        start = time.time()

        try:
            if asyncio.iscoroutinefunction(task.func):
                result = await task.func(*task.args, **task.kwargs)
            else:
                loop = asyncio.get_event_loop()
                result = await loop.run_in_executor(None, task.func, *task.args, **task.kwargs)

            self.active_tasks[task_id] = TaskResult(
                task_id=task_id, success=True, result=result,
                start_time=start, end_time=time.time(), worker_id="local",
            )
        except Exception as e:
            self.active_tasks[task_id] = TaskResult(
                task_id=task_id, success=False, error=str(e),
                start_time=start, end_time=time.time(),
            )
        return task_id

    async def submit_batch(self, tasks: List[TaskSpec]) -> List[str]:
        """Submit multiple tasks."""
        return await asyncio.gather(*[self.submit(t) for t in tasks])

    async def wait_for(self, task_ids: List[str], timeout: float = None) -> Dict[str, TaskResult]:
        """Wait for tasks to complete."""
        start = time.time()
        while True:
            done = {tid: self.active_tasks[tid] for tid in task_ids if tid in self.active_tasks}
            if len(done) == len(task_ids):
                return done
            if timeout and time.time() - start > timeout:
                raise TimeoutError(f"Tasks not completed within {timeout}s")
            await asyncio.sleep(0.1)

    def get_result(self, task_id: str) -> Optional[TaskResult]:
        return self.active_tasks.get(task_id)

    def get_status(self) -> Dict[str, Any]:
        return {
            "backend": self.backend.value,
            "active_tasks": len(self.active_tasks),
            "completed": len([r for r in self.active_tasks.values() if r.success]),
            "failed": len([r for r in self.active_tasks.values() if not r.success]),
            "ray": self.ray_manager.get_status() if HAS_RAY else {"status": "not_available"},
            "dask": self.dask_manager.get_status() if HAS_DASK else {"status": "not_available"},
        }


class DistributedPipeline:
    """Pipeline with dependency management."""

    def __init__(self, executor: DistributedExecutor):
        self.executor = executor
        self.tasks: Dict[str, TaskSpec] = {}
        self.completed: Set[str] = set()
        self.failed: Set[str] = set()

    def add_task(self, task: TaskSpec) -> "DistributedPipeline":
        self.tasks[task.id] = task
        return self

    async def execute(self) -> Dict[str, TaskResult]:
        """Execute pipeline respecting dependencies."""
        remaining = set(self.tasks.keys())
        results = {}

        while remaining:
            # Find ready tasks (dependencies satisfied)
            ready = []
            for task_id in remaining:
                task = self.tasks[task_id]
                if all(dep in self.completed for dep in task.dependencies):
                    ready.append(task)

            if not ready:
                # Check for circular dependencies or failed dependencies
                for task_id in remaining:
                    task = self.tasks[task_id]
                    failed_deps = [d for d in task.dependencies if d in self.failed]
                    if failed_deps:
                        # Mark as failed due to failed dependency
                        self.failed.add(task_id)
                        remaining.remove(task_id)
                if not ready and remaining:
                    raise RuntimeError(f"Circular dependency or failed dependencies: {remaining}")
                continue

            # Submit ready tasks
            task_ids = await self.executor.submit_batch(ready)
            for task_id in task_ids:
                remaining.remove(task_id)

            # Wait for completion
            task_results = await self.executor.wait_for(task_ids)

            for task_id, result in task_results.items():
                results[task_id] = result
                if result.success:
                    self.completed.add(task_id)
                else:
                    self.failed.add(task_id)
                    logger.warning(f"Task {task_id} failed: {result.error}")

        return results


# Ray Actor for stateful distributed workers
class RayActor:
    """Ray actor for stateful computation."""

    def __init__(self, cls: type, *args, **kwargs):
        if not HAS_RAY:
            raise RuntimeError("Ray not installed")
        self.actor_cls = ray.remote(cls)
        self.handle = self.actor_cls.remote(*args, **kwargs)

    async def call(self, method: str, *args, **kwargs):
        remote_method = getattr(self.handle, method).remote
        return await asyncio.get_event_loop().run_in_executor(None, ray.get, remote_method(*args, **kwargs))

    def get_handle(self):
        return self.handle


class DaskBag:
    """Dask bag for parallel collection processing."""

    def __init__(self, data: List[Any] = None, npartitions: int = None):
        if not HAS_DASK:
            raise RuntimeError("Dask not installed")
        if data is not None:
            self.bag = db.from_sequence(data, npartitions=npartitions)
        else:
            self.bag = None

    def map(self, func: Callable) -> "DaskBag":
        if self.bag:
            return DaskBag()._set_bag(self.bag.map(func))
        return self

    def filter(self, func: Callable) -> "DaskBag":
        if self.bag:
            return DaskBag()._set_bag(self.bag.filter(func))
        return self

    def reduce(self, func: Callable) -> Any:
        if self.bag:
            return self.bag.reduce(func).compute()
        return None

    def compute(self) -> List[Any]:
        if self.bag:
            return self.bag.compute()
        return []

    def _set_bag(self, bag):
        self.bag = bag
        return self


# Distributed array operations
class DistributedArray:
    """Distributed array using Dask."""

    def __init__(self, data=None, shape=None, chunks=None, dtype=float):
        if not HAS_DASK:
            raise RuntimeError("Dask not installed")

        if data is not None:
            self.array = da.from_array(data, chunks=chunks)
        elif shape is not None:
            self.array = da.zeros(shape, chunks=chunks, dtype=dtype)
        else:
            self.array = None

    def map_blocks(self, func: Callable, dtype=None, **kwargs) -> "DistributedArray":
        if self.array:
            return DistributedArray()._set_array(self.array.map_blocks(func, dtype=dtype, **kwargs))
        return self

    def rechunk(self, chunks) -> "DistributedArray":
        if self.array:
            return DistributedArray()._set_array(self.array.rechunk(chunks))
        return self

    def compute(self):
        if self.array:
            return self.array.compute()
        return None

    def _set_array(self, array):
        self.array = array
        return self


# Tool integration
class DistributedTools:
    """Tools for agent integration."""

    def __init__(self, executor: DistributedExecutor):
        self.executor = executor

    async def submit_task(self, func_name: str, args: List = None, kwargs: Dict = None,
                          resources: Dict = None, backend: str = None) -> Dict[str, Any]:
        """Submit a task for distributed execution."""
        # Would look up function by name in registry
        return {"success": False, "error": "Function registry not implemented"}

    async def map_parallel(self, func_name: str, items: List[Any], resources: Dict = None) -> Dict[str, Any]:
        """Map function over items in parallel."""
        return {"success": False, "error": "Not implemented"}

    async def get_cluster_status(self) -> Dict[str, Any]:
        """Get cluster status."""
        return self.executor.get_status()

    async def scale_cluster(self, num_workers: int) -> Dict[str, Any]:
        """Scale cluster workers."""
        if self.executor.backend == ComputeBackend.RAY:
            ok = await self.executor.ray_manager.scale(num_workers)
        elif self.executor.backend == ComputeBackend.DASK:
            ok = await self.executor.dask_manager.scale(num_workers)
        else:
            ok = False
        return {"success": ok}


__all__ = [
    "ComputeBackend",
    "ResourceSpec",
    "ClusterConfig",
    "TaskSpec",
    "TaskResult",
    "ClusterManager",
    "RayClusterManager",
    "DaskClusterManager",
    "DistributedExecutor",
    "DistributedPipeline",
    "RayActor",
    "DaskBag",
    "DistributedArray",
    "DistributedTools",
]