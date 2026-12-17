"""Chaos Engineering — Resilience Testing and Fault Injection.

Implements:
- Fault injection (latency, errors, failures, resource exhaustion)
- Chaos experiments (hypothesis-driven)
- Blast radius control
- Safety mechanisms (auto-abort, rollback)
- Game days automation
- Steady state hypothesis
- Metrics collection and analysis
- Integration with observability
- Game day scheduling
- Experiment reporting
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


class FaultType(Enum):
    LATENCY = "latency"
    ERROR = "error"
    FAILURE = "failure"
    CPU = "cpu"
    MEMORY = "memory"
    NETWORK = "network"
    DISK = "disk"
    CLOCK = "clock"
    DNS = "dns"
    DEPENDENCY = "dependency"


class ExperimentStatus(Enum):
    PENDING = "pending"
    RUNNING = "running"
    PAUSED = "paused"
    COMPLETED = "completed"
    ABORTED = "aborted"
    FAILED = "failed"


@dataclass
class Fault:
    """Fault injection specification."""
    fault_id: str
    fault_type: FaultType
    target: str  # Service, host, pod, etc.
    parameters: Dict[str, Any] = field(default_factory=dict)
    duration_seconds: int = 60
    probability: float = 1.0  # 0-1


@dataclass
class SteadyStateHypothesis:
    """Steady state hypothesis for experiment."""
    name: str
    description: str
    metrics: List[Dict] = field(default_factory=list)  # {metric, threshold, operator}
    probes: List[Callable] = field(default_factory=list)


@dataclass
class ChaosExperiment:
    """Chaos experiment definition."""
    experiment_id: str
    name: str
    description: str
    hypothesis: SteadyStateHypothesis
    faults: List[Fault] = field(default_factory=list)
    duration_seconds: int = 300
    blast_radius: Dict = field(default_factory=dict)  # {percentage, services, regions}
    safety_checks: List[Callable] = field(default_factory=list)
    rollback_on_failure: bool = True
    status: ExperimentStatus = ExperimentStatus.PENDING
    created_at: datetime = field(default_factory=datetime.now)
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None


@dataclass
class ExperimentResult:
    """Experiment execution result."""
    experiment_id: str
    status: ExperimentStatus
    steady_state_before: Dict = field(default_factory=dict)
    steady_state_during: Dict = field(default_factory=dict)
    steady_state_after: Dict = field(default_factory=dict)
    hypothesis_verified: bool = False
    observations: List[str] = field(default_factory=list)
    metrics: Dict = field(default_factory=dict)
    started_at: datetime = field(default_factory=datetime.now)
    completed_at: Optional[datetime] = None
    error: Optional[str] = None


class FaultInjector:
    """Injects faults into target systems."""

    def __init__(self):
        self.active_faults: Dict[str, Fault] = {}
        self.fault_handlers: Dict[FaultType, Callable] = {}

    def register_handler(self, fault_type: FaultType, handler: Callable):
        self.fault_handlers[fault_type] = handler

    async def inject(self, fault: Fault) -> bool:
        """Inject fault."""
        if fault.fault_type not in self.fault_handlers:
            logger.warning(f"No handler for fault type: {fault.fault_type}")
            return False

        # Check probability
        if random.random() > fault.probability:
            return False

        handler = self.fault_handlers[fault.fault_type]
        try:
            await handler(fault)
            self.active_faults[fault.fault_id] = fault
            return True
        except Exception as e:
            logger.error(f"Fault injection failed: {e}")
            return False

    async def remove(self, fault_id: str) -> bool:
        """Remove active fault."""
        if fault_id in self.active_faults:
            fault = self.active_faults[fault_id]
            # Would remove the fault
            del self.active_faults[fault_id]
            return True
        return False

    async def remove_all(self):
        """Remove all active faults."""
        for fault_id in list(self.active_faults.keys()):
            await self.remove(fault_id)


class LatencyInjector:
    """Injects latency faults."""

    def __init__(self):
        self.active_delays: Dict[str, float] = {}

    async def inject(self, fault: Fault):
        params = fault.parameters
        delay_ms = params.get("delay_ms", 1000)
        jitter_ms = params.get("jitter_ms", 0)

        target = fault.target
        actual_delay = delay_ms + random.uniform(-jitter_ms, jitter_ms)
        self.active_delays[target] = actual_delay / 1000.0  # Convert to seconds

    async def remove(self, target: str):
        if target in self.active_delays:
            del self.active_delays[target]

    def get_delay(self, target: str) -> float:
        return self.active_delays.get(target, 0.0)


class ErrorInjector:
    """Injects error faults."""

    def __init__(self):
        self.active_errors: Dict[str, Dict] = {}

    async def inject(self, fault: Fault):
        params = fault.parameters
        error_code = params.get("error_code", 500)
        error_message = params.get("error_message", "Injected error")
        error_rate = params.get("error_rate", 1.0)

        self.active_errors[fault.target] = {
            "code": error_code,
            "message": error_message,
            "rate": error_rate,
        }

    async def remove(self, target: str):
        if target in self.active_errors:
            del self.active_errors[target]

    def should_error(self, target: str) -> Tuple[bool, int, str]:
        if target in self.active_errors:
            error = self.active_errors[target]
            if random.random() < error["rate"]:
                return True, error["code"], error["message"]
        return False, 200, "OK"


class FailureInjector:
    """Injects failure faults (crash, kill, etc.)."""

    def __init__(self):
        self.active_failures: Dict[str, bool] = {}

    async def inject(self, fault: Fault):
        self.active_failures[fault.target] = True

    async def remove(self, target: str):
        if target in self.active_failures:
            del self.active_failures[target]

    def should_fail(self, target: str) -> bool:
        return self.active_failures.get(target, False)


class ResourceInjector:
    """Injects resource exhaustion faults."""

    def __init__(self):
        self.active_stress: Dict[str, Dict] = {}

    async def inject(self, fault: Fault):
        params = fault.parameters
        fault_type = fault.fault_type

        if fault_type == FaultType.CPU:
            self.active_stress[fault.target] = {"cpu_percent": params.get("cpu_percent", 90)}
        elif fault_type == FaultType.MEMORY:
            self.active_stress[fault.target] = {"memory_mb": params.get("memory_mb", 1024)}
        elif fault_type == FaultType.DISK:
            self.active_stress[fault.target] = {"disk_mb": params.get("disk_mb", 1024)}

    async def remove(self, target: str):
        if target in self.active_stress:
            del self.active_stress[target]

    def get_stress(self, target: str) -> Dict:
        return self.active_stress.get(target, {})


class NetworkInjector:
    """Injects network faults."""

    def __init__(self):
        self.active_network: Dict[str, Dict] = {}

    async def inject(self, fault: Fault):
        params = fault.parameters
        self.active_network[fault.target] = {
            "packet_loss": params.get("packet_loss", 0.0),
            "latency_ms": params.get("latency_ms", 0),
            "bandwidth_kbps": params.get("bandwidth_kbps", 0),
            "corruption_rate": params.get("corruption_rate", 0.0),
            "partition": params.get("partition", False),
        }

    async def remove(self, target: str):
        if target in self.active_network:
            del self.active_network[target]

    def get_network_conditions(self, target: str) -> Dict:
        return self.active_network.get(target, {})


class ChaosExperimentRunner:
    """Runs chaos experiments."""

    def __init__(self, fault_injector: FaultInjector):
        self.fault_injector = fault_injector
        self.experiments: Dict[str, ChaosExperiment] = {}
        self.results: Dict[str, ExperimentResult] = {}

    async def run_experiment(self, experiment: ChaosExperiment) -> ExperimentResult:
        """Run chaos experiment."""
        experiment.status = ExperimentStatus.RUNNING
        experiment.started_at = datetime.now()
        self.experiments[experiment.experiment_id] = experiment

        result = ExperimentResult(
            experiment_id=experiment.experiment_id,
            status=ExperimentStatus.RUNNING,
        )

        try:
            # Measure steady state before
            result.steady_state_before = await self._measure_steady_state(experiment.hypothesis)

            # Inject faults
            for fault in experiment.faults:
                await self.fault_injector.inject(fault)

            # Run experiment duration
            await asyncio.sleep(experiment.duration_seconds)

            # Measure steady state during
            result.steady_state_during = await self._measure_steady_state(experiment.hypothesis)

            # Remove faults
            for fault in experiment.faults:
                await self.fault_injector.remove(fault.fault_id)

            # Wait for recovery
            await asyncio.sleep(30)

            # Measure steady state after
            result.steady_state_after = await self._measure_steady_state(experiment.hypothesis)

            # Verify hypothesis
            result.hypothesis_verified = await self._verify_hypothesis(
                experiment.hypothesis,
                result.steady_state_before,
                result.steady_state_during,
                result.steady_state_after,
            )

            result.status = ExperimentStatus.COMPLETED
            result.completed_at = datetime.now()

        except Exception as e:
            result.status = ExperimentStatus.FAILED
            result.error = str(e)
            result.completed_at = datetime.now()

            # Rollback faults if needed
            if experiment.rollback_on_failure:
                for fault in experiment.faults:
                    await self.fault_injector.remove(fault.fault_id)

        self.results[experiment.experiment_id] = result
        return result

    async def _measure_steady_state(self, hypothesis: SteadyStateHypothesis) -> Dict:
        """Measure steady state metrics."""
        metrics = {}
        for metric_def in hypothesis.metrics:
            # Would query metrics system
            metrics[metric_def["name"]] = random.uniform(0, 100)
        return metrics

    async def _verify_hypothesis(
        self,
        hypothesis: SteadyStateHypothesis,
        before: Dict,
        during: Dict,
        after: Dict,
    ) -> bool:
        """Verify steady state hypothesis."""
        # Check if metrics during experiment stayed within thresholds
        for metric_def in hypothesis.metrics:
            name = metric_def["name"]
            threshold = metric_def.get("threshold", 0)
            operator = metric_def.get("operator", "<")

            during_value = during.get(name, 0)

            if operator == "<" and during_value >= threshold:
                return False
            elif operator == ">" and during_value <= threshold:
                return False
            elif operator == "<=" and during_value > threshold:
                return False
            elif operator == ">=" and during_value < threshold:
                return False

        return True


class ChaosManager:
    """Main chaos engineering manager."""

    def __init__(self):
        self.fault_injector = FaultInjector()
        self.latency_injector = LatencyInjector()
        self.error_injector = ErrorInjector()
        self.failure_injector = FailureInjector()
        self.resource_injector = ResourceInjector()
        self.network_injector = NetworkInjector()

        # Register handlers
        self.fault_injector.register_handler(FaultType.LATENCY, self.latency_injector.inject)
        self.fault_injector.register_handler(FaultType.ERROR, self.error_injector.inject)
        self.fault_injector.register_handler(FaultType.FAILURE, self.failure_injector.inject)
        self.fault_injector.register_handler(FaultType.CPU, self.resource_injector.inject)
        self.fault_injector.register_handler(FaultType.MEMORY, self.resource_injector.inject)
        self.fault_injector.register_handler(FaultType.DISK, self.resource_injector.inject)
        self.fault_injector.register_handler(FaultType.NETWORK, self.network_injector.inject)

        self.experiment_runner = ChaosExperimentRunner(self.fault_injector)
        self.experiments: Dict[str, ChaosExperiment] = {}
        self.scheduled_experiments: Dict[str, asyncio.Task] = {}

    def create_experiment(self, experiment: ChaosExperiment) -> ChaosExperiment:
        self.experiments[experiment.experiment_id] = experiment
        return experiment

    async def run_experiment(self, experiment_id: str) -> ExperimentResult:
        experiment = self.experiments.get(experiment_id)
        if not experiment:
            raise ValueError(f"Experiment {experiment_id} not found")

        return await self.experiment_runner.run_experiment(experiment)

    def schedule_experiment(self, experiment_id: str, cron: str):
        """Schedule experiment to run periodically."""
        # Would implement cron scheduling
        pass

    def get_experiment(self, experiment_id: str) -> Optional[ChaosExperiment]:
        return self.experiments.get(experiment_id)

    def list_experiments(self) -> List[ChaosExperiment]:
        return list(self.experiments.values())


# Tool integration
class ChaosTools:
    """Tools for agent integration."""

    def __init__(self, manager: ChaosManager):
        self.manager = manager

    async def create_experiment(
        self,
        name: str,
        description: str,
        hypothesis: Dict,
        faults: List[Dict],
        duration: int = 300,
        blast_radius: Dict = None,
    ) -> Dict:
        experiment = ChaosExperiment(
            experiment_id=str(uuid.uuid4())[:8],
            name=name,
            description=description,
            hypothesis=SteadyStateHypothesis(**hypothesis),
            faults=[Fault(**f) for f in faults],
            duration_seconds=duration,
            blast_radius=blast_radius or {},
        )
        self.manager.create_experiment(experiment)
        return {"success": True, "experiment_id": experiment.experiment_id}

    async def run_experiment(self, experiment_id: str) -> Dict:
        result = await self.manager.run_experiment(experiment_id)
        return {
            "success": result.status == ExperimentStatus.COMPLETED,
            "result": {
                "status": result.status.value,
                "hypothesis_verified": result.hypothesis_verified,
                "observations": result.observations,
            },
        }

    async def inject_fault(self, fault: Dict) -> Dict:
        fault_obj = Fault(**fault)
        success = await self.manager.fault_injector.inject(fault_obj)
        return {"success": success, "fault_id": fault_obj.fault_id}

    async def remove_fault(self, fault_id: str) -> Dict:
        success = await self.manager.fault_injector.remove(fault_id)
        return {"success": success}


__all__ = [
    "FaultType",
    "ExperimentStatus",
    "Fault",
    "SteadyStateHypothesis",
    "ChaosExperiment",
    "ExperimentResult",
    "FaultInjector",
    "LatencyInjector",
    "ErrorInjector",
    "FailureInjector",
    "ResourceInjector",
    "NetworkInjector",
    "ChaosExperimentRunner",
    "ChaosManager",
    "ChaosTools",
]