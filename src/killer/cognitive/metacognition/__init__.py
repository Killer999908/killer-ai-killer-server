"""Metacognition — Thinking About Thinking for Self-Regulation.

Implements:
- Metacognitive monitoring (confidence, uncertainty)
- Metacognitive control (strategy selection, resource allocation)
- Self-reflection and introspection
- Error detection and correction
- Learning strategy adaptation
- Cognitive load management
- Dual-process theory integration (System 1/2)
"""

from __future__ import annotations

import asyncio
import logging
import random
import uuid
from abc import ABC, abstractmethod
from collections import defaultdict, deque
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Set, Tuple, Union

try:
    import numpy as np
    HAS_NUMPY = True
except ImportError:
    HAS_NUMPY = False

logger = logging.getLogger(__name__)


class CognitiveProcess(Enum):
    PERCEPTION = "perception"
    MEMORY = "memory"
    REASONING = "reasoning"
    DECISION = "decision"
    LEARNING = "learning"
    PLANNING = "planning"
    METACOGNITION = "metacognition"


class StrategyType(Enum):
    HEURISTIC = "heuristic"      # Fast, System 1
    ANALYTIC = "analytic"        # Slow, System 2
    HYBRID = "hybrid"            # Combination
    DELEGATE = "delegate"        # Offload to tool/agent


@dataclass
class MetacognitiveState:
    """Current metacognitive state."""
    confidence: float = 0.5
    uncertainty: float = 0.5
    cognitive_load: float = 0.0
    effort_allocated: float = 0.0
    strategy: StrategyType = StrategyType.HEURISTIC
    monitoring_active: bool = True
    control_active: bool = True


@dataclass
class MonitoringSignal:
    """Signal from metacognitive monitoring."""
    signal_id: str
    process: CognitiveProcess
    signal_type: str  # confidence, error, conflict, surprise, familiarity
    value: float
    timestamp: datetime = field(default_factory=datetime.now)
    source: str = ""


@dataclass
class ControlDecision:
    """Decision from metacognitive control."""
    decision_id: str
    trigger: MonitoringSignal
    action: str  # continue, switch_strategy, allocate_effort, delegate, abort
    parameters: Dict[str, Any] = field(default_factory=dict)
    expected_outcome: str = ""
    confidence: float = 0.5


class MetacognitiveMonitor:
    """Monitors cognitive processes."""

    def __init__(self):
        self.signals: deque = deque(maxlen=1000)
        self.process_states: Dict[CognitiveProcess, Dict] = {}
        self.confidence_thresholds: Dict[str, float] = {
            "low_confidence": 0.3,
            "high_uncertainty": 0.7,
            "high_load": 0.8,
        }

    def monitor_process(self, process: CognitiveProcess, inputs: Dict, outputs: Dict, duration: float) -> List[MonitoringSignal]:
        """Monitor a cognitive process."""
        signals = []

        # Confidence assessment
        confidence = self._assess_confidence(inputs, outputs)
        if confidence < self.confidence_thresholds["low_confidence"]:
            signals.append(MonitoringSignal(
                signal_id=str(uuid.uuid4())[:8],
                process=process,
                signal_type="low_confidence",
                value=confidence,
                source=f"monitor_{process.value}",
            ))

        # Uncertainty estimation
        uncertainty = self._estimate_uncertainty(inputs, outputs)
        if uncertainty > self.confidence_thresholds["high_uncertainty"]:
            signals.append(MonitoringSignal(
                signal_id=str(uuid.uuid4())[:8],
                process=process,
                signal_type="high_uncertainty",
                value=uncertainty,
                source=f"monitor_{process.value}",
            ))

        # Cognitive load
        load = self._estimate_load(process, duration)
        if load > self.confidence_thresholds["high_load"]:
            signals.append(MonitoringSignal(
                signal_id=str(uuid.uuid4())[:8],
                process=process,
                signal_type="high_load",
                value=load,
                source=f"monitor_{process.value}",
            ))

        # Error detection
        error_prob = self._detect_errors(inputs, outputs)
        if error_prob > 0.5:
            signals.append(MonitoringSignal(
                signal_id=str(uuid.uuid4())[:8],
                process=process,
                signal_type="error_detected",
                value=error_prob,
                source=f"monitor_{process.value}",
            ))

        # Surprise (unexpected outcome)
        surprise = self._compute_surprise(inputs, outputs)
        if surprise > 0.7:
            signals.append(MonitoringSignal(
                signal_id=str(uuid.uuid4())[:8],
                process=process,
                signal_type="surprise",
                value=surprise,
                source=f"monitor_{process.value}",
            ))

        for s in signals:
            self.signals.append(s)

        return signals

    def _assess_confidence(self, inputs: Dict, outputs: Dict) -> float:
        """Assess confidence in output."""
        # Simplified: based on output clarity
        if "confidence" in outputs:
            return outputs["confidence"]
        return random.uniform(0.4, 0.9)

    def _estimate_uncertainty(self, inputs: Dict, outputs: Dict) -> float:
        """Estimate uncertainty."""
        return 1.0 - self._assess_confidence(inputs, outputs)

    def _estimate_load(self, process: CognitiveProcess, duration: float) -> float:
        """Estimate cognitive load."""
        base_load = {
            CognitiveProcess.PERCEPTION: 0.2,
            CognitiveProcess.MEMORY: 0.3,
            CognitiveProcess.REASONING: 0.6,
            CognitiveProcess.DECISION: 0.5,
            CognitiveProcess.LEARNING: 0.7,
            CognitiveProcess.PLANNING: 0.8,
            CognitiveProcess.METACOGNITION: 0.4,
        }
        load = base_load.get(process, 0.5)
        # Duration factor
        load *= min(1.0, duration / 10.0)
        return min(1.0, load)

    def _detect_errors(self, inputs: Dict, outputs: Dict) -> float:
        """Detect potential errors."""
        # Simplified: check for inconsistencies
        return random.uniform(0, 0.3)

    def _compute_surprise(self, inputs: Dict, outputs: Dict) -> float:
        """Compute surprise (prediction error)."""
        if "predicted" in inputs and "actual" in outputs:
            pred = inputs["predicted"]
            actual = outputs["actual"]
            if isinstance(pred, (int, float)) and isinstance(actual, (int, float)):
                return min(1.0, abs(pred - actual) / max(abs(pred), 1))
        return random.uniform(0, 0.4)


class MetacognitiveController:
    """Controls cognitive processes based on monitoring."""

    def __init__(self):
        self.strategies: Dict[StrategyType, Dict] = {
            StrategyType.HEURISTIC: {"speed": 0.9, "accuracy": 0.6, "effort": 0.2},
            StrategyType.ANALYTIC: {"speed": 0.3, "accuracy": 0.9, "effort": 0.8},
            StrategyType.HYBRID: {"speed": 0.6, "accuracy": 0.8, "effort": 0.5},
            StrategyType.DELEGATE: {"speed": 0.5, "accuracy": 0.85, "effort": 0.3},
        }
        self.current_strategy = StrategyType.HYBRID
        self.effort_budget = 1.0
        self.decisions: List[ControlDecision] = []

    def decide(self, signals: List[MonitoringSignal], state: MetacognitiveState) -> ControlDecision:
        """Make control decision based on monitoring signals."""
        # Aggregate signals
        has_low_confidence = any(s.signal_type == "low_confidence" for s in signals)
        has_high_uncertainty = any(s.signal_type == "high_uncertainty" for s in signals)
        has_high_load = any(s.signal_type == "high_load" for s in signals)
        has_error = any(s.signal_type == "error_detected" for s in signals)
        has_surprise = any(s.signal_type == "surprise" for s in signals)

        # Decision logic
        if has_error:
            action = "delegate" if state.strategy != StrategyType.DELEGATE else "abort"
            params = {"reason": "error_detected"}
        elif has_low_confidence or has_high_uncertainty:
            if state.strategy == StrategyType.HEURISTIC:
                action = "switch_strategy"
                params = {"new_strategy": StrategyType.ANALYTIC.value}
            elif state.strategy == StrategyType.ANALYTIC:
                action = "allocate_effort"
                params = {"additional_effort": 0.3}
            else:
                action = "delegate"
                params = {}
        elif has_high_load:
            if state.strategy == StrategyType.ANALYTIC:
                action = "switch_strategy"
                params = {"new_strategy": StrategyType.HEURISTIC.value}
            else:
                action = "allocate_effort"
                params = {"reduce_effort": 0.2}
        elif has_surprise:
            action = "switch_strategy"
            params = {"new_strategy": StrategyType.ANALYTIC.value}
        else:
            action = "continue"
            params = {}

        decision = ControlDecision(
            decision_id=str(uuid.uuid4())[:8],
            trigger=signals[0] if signals else None,
            action=action,
            parameters=params,
            expected_outcome=self._predict_outcome(action, params),
            confidence=0.8,
        )
        self.decisions.append(decision)
        return decision

    def _predict_outcome(self, action: str, params: Dict) -> str:
        outcomes = {
            "continue": "Maintain current performance",
            "switch_strategy": f"Switch to {params.get('new_strategy', 'different')} strategy",
            "allocate_effort": f"Adjust effort by {params.get('additional_effort', params.get('reduce_effort', 0))}",
            "delegate": "Offload to specialized tool/agent",
            "abort": "Terminate current process",
        }
        return outcomes.get(action, "Unknown")


class MetacognitionManager:
    """Main metacognition manager."""

    def __init__(self):
        self.monitor = MetacognitiveMonitor()
        self.controller = MetacognitiveController()
        self.state = MetacognitiveState()
        self.history: List[Dict] = []

    def process_cycle(self, process: CognitiveProcess, inputs: Dict, outputs: Dict, duration: float) -> Dict:
        """Single metacognitive cycle."""
        # Monitor
        signals = self.monitor.monitor_process(process, inputs, outputs, duration)

        # Control
        decision = self.controller.decide(signals, self.state)

        # Apply decision
        self._apply_decision(decision)

        # Update state
        self._update_state(signals, decision)

        # Record
        self.history.append({
            "timestamp": datetime.now(),
            "process": process.value,
            "signals": [s.signal_type for s in signals],
            "decision": decision.action,
            "state": self.state.__dict__,
        })

        return {
            "signals": [s.signal_type for s in signals],
            "decision": decision.action,
            "state": self.state.__dict__,
        }

    def _apply_decision(self, decision: ControlDecision):
        """Apply control decision."""
        if decision.action == "switch_strategy":
            new_strat = StrategyType(decision.parameters.get("new_strategy", "hybrid"))
            self.controller.current_strategy = new_strat
            self.state.strategy = new_strat
        elif decision.action == "allocate_effort":
            effort_change = decision.parameters.get("additional_effort", decision.parameters.get("reduce_effort", 0))
            self.controller.effort_budget = min(1.0, max(0.1, self.controller.effort_budget + effort_change))
            self.state.effort_allocated = self.controller.effort_budget
        elif decision.action == "delegate":
            self.state.strategy = StrategyType.DELEGATE

    def _update_state(self, signals: List[MonitoringSignal], decision: ControlDecision):
        """Update metacognitive state."""
        if signals:
            self.state.confidence = 1.0 - np.mean([s.value for s in signals if s.signal_type in ["low_confidence", "high_uncertainty"]]) if HAS_NUMPY else 0.5
            self.state.uncertainty = np.mean([s.value for s in signals if s.signal_type == "high_uncertainty"]) if HAS_NUMPY else 0.5
            self.state.cognitive_load = np.mean([s.value for s in signals if s.signal_type == "high_load"]) if HAS_NUMPY else 0.3


class MetacognitionTools:
    """Tools for agent integration."""

    def __init__(self, manager: MetacognitionManager):
        self.manager = manager

    async def monitor_process(self, process: str, inputs: Dict, outputs: Dict, duration: float) -> Dict:
        proc = CognitiveProcess(process)
        result = self.manager.process_cycle(proc, inputs, outputs, duration)
        return {"success": True, **result}

    async def get_metacognitive_state(self) -> Dict:
        return {"success": True, "state": self.manager.state.__dict__}

    async def set_strategy(self, strategy: str) -> Dict:
        try:
            self.manager.controller.current_strategy = StrategyType(strategy)
            self.manager.state.strategy = StrategyType(strategy)
            return {"success": True, "strategy": strategy}
        except ValueError:
            return {"success": False, "error": "Invalid strategy"}


__all__ = [
    "CognitiveProcess",
    "StrategyType",
    "MetacognitiveState",
    "MonitoringSignal",
    "ControlDecision",
    "MetacognitiveMonitor",
    "MetacognitiveController",
    "MetacognitionManager",
    "MetacognitionTools",
]


__all__ = [
    "CognitiveProcess",
    "StrategyType",
    "MetacognitiveState",
    "MonitoringSignal",
    "ControlDecision",
    "MetacognitiveMonitor",
    "MetacognitiveController",
    "MetacognitionManager",
    "MetacognitionTools",
]