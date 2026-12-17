"""Dual Process Theory — System 1 (Fast) and System 2 (Slow) Thinking.

Implements Kahneman's Dual Process Theory:
- System 1: Fast, automatic, intuitive, heuristic-based
- System 2: Slow, effortful, analytical, rule-based
- Conflict detection and resolution
- Automatic vs controlled processing
- Cognitive biases modeling
- Adaptive switching between systems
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


class ThinkingSystem(Enum):
    SYSTEM_1 = "system_1"  # Fast, automatic, intuitive
    SYSTEM_2 = "system_2"  # Slow, effortful, analytical


@dataclass
class CognitiveTask:
    """Task requiring cognitive processing."""
    task_id: str
    description: str
    complexity: float  # 0-1
    familiarity: float  # 0-1
    time_pressure: float  # 0-1
    stakes: float  # 0-1
    required_accuracy: float  # 0-1
    domain: str = ""


@dataclass
class System1Output:
    """Output from System 1 (fast)."""
    response: Any
    confidence: float
    heuristics_used: List[str]
    biases_triggered: List[str]
    processing_time: float  # ms


@dataclass
class System2Output:
    """Output from System 2 (slow)."""
    response: Any
    confidence: float
    reasoning_steps: List[str]
    rules_applied: List[str]
    effort_expended: float  # 0-1
    processing_time: float  # ms


class System1Processor:
    """System 1: Fast, automatic, intuitive processing."""

    def __init__(self):
        self.heuristics = {
            "availability": self._availability_heuristic,
            "representativeness": self._representativeness_heuristic,
            "anchoring": self._anchoring_heuristic,
            "affect": self._affect_heuristic,
            "recognition": self._recognition_heuristic,
            "fluency": self._fluency_heuristic,
        }
        self.biases = {
            "confirmation": 0.3,
            "overconfidence": 0.4,
            "hindsight": 0.2,
            "framing": 0.25,
            "sunk_cost": 0.2,
            "availability": 0.35,
        }

    def process(self, task: CognitiveTask) -> System1Output:
        """Process task using System 1."""
        start = datetime.now()

        # Select applicable heuristics
        applicable = self._select_heuristics(task)
        responses = []
        heuristics_used = []
        biases_triggered = []

        for h_name in applicable:
            heuristic_fn = self.heuristics[h_name]
            response = heuristic_fn(task)
            responses.append(response)
            heuristics_used.append(h_name)

            # Check for bias
            if random.random() < self.biases.get(h_name, 0):
                biases_triggered.append(h_name)

        # Aggregate responses (simple voting)
        if responses:
            if HAS_NUMPY:
                response = max(set(responses), key=responses.count)
            else:
                response = responses[0]
        else:
            response = "default"

        # Confidence based on familiarity and heuristic agreement
        confidence = task.familiarity * 0.7 + (1 - len(biases_triggered) * 0.1)

        return System1Output(
            response=response,
            confidence=confidence,
            heuristics_used=heuristics_used,
            biases_triggered=biases_triggered,
            processing_time=(datetime.now() - start).total_seconds() * 1000,
        )

    def _select_heuristics(self, task: CognitiveTask) -> List[str]:
        """Select heuristics based on task features."""
        selected = []
        if task.familiarity > 0.5:
            selected.append("recognition")
        if task.complexity < 0.5:
            selected.append("fluency")
        if task.time_pressure > 0.5:
            selected.append("availability")
        if task.stakes < 0.3:
            selected.append("affect")
        if task.domain in ["social", "probability"]:
            selected.append("representativeness")
        if task.domain in ["negotiation", "estimation"]:
            selected.append("anchoring")
        return selected if selected else ["availability"]

    def _availability_heuristic(self, task: CognitiveTask) -> str:
        return "availability_based_response"

    def _representativeness_heuristic(self, task: CognitiveTask) -> str:
        return "representativeness_based_response"

    def _anchoring_heuristic(self, task: CognitiveTask) -> str:
        return "anchoring_based_response"

    def _affect_heuristic(self, task: CognitiveTask) -> str:
        return "affect_based_response"

    def _recognition_heuristic(self, task: CognitiveTask) -> str:
        return "recognition_based_response"

    def _fluency_heuristic(self, task: CognitiveTask) -> str:
        return "fluency_based_response"


class System2Processor:
    """System 2: Slow, effortful, analytical processing."""

    def __init__(self):
        self.reasoning_strategies = {
            "logical_deduction": self._logical_deduction,
            "probabilistic_reasoning": self._probabilistic_reasoning,
            "causal_reasoning": self._causal_reasoning,
            "analogical_reasoning": self._analogical_reasoning,
            "counterfactual_reasoning": self._counterfactual_reasoning,
        }
        self.rules = {}

    def add_rule(self, name: str, rule_fn: Callable):
        self.rules[name] = rule_fn

    def process(self, task: CognitiveTask, system1_output: System1Output = None) -> System2Output:
        """Process task using System 2."""
        start = datetime.now()

        reasoning_steps = []
        rules_applied = []
        effort = 0.0

        # Check if System 1 output needs correction
        if system1_output and system1_output.biases_triggered:
            reasoning_steps.append(f"Detected biases: {system1_output.biases_triggered}")
            effort += 0.2

        # Select reasoning strategy based on task
        strategy = self._select_strategy(task)
        reasoning_steps.append(f"Selected strategy: {strategy}")

        # Apply reasoning
        if strategy in self.reasoning_strategies:
            response = self.reasoning_strategies[strategy](task)
            reasoning_steps.append(f"Applied {strategy}")
        else:
            response = "analytical_response"
            reasoning_steps.append("Default analytical processing")

        # Apply relevant rules
        for rule_name, rule_fn in self.rules.items():
            if self._rule_applicable(rule_name, task):
                rule_result = rule_fn(task)
                reasoning_steps.append(f"Applied rule: {rule_name}")
                rules_applied.append(rule_name)
                effort += 0.1

        # Verify consistency
        if system1_output:
            consistent = self._check_consistency(system1_output.response, response)
            if not consistent:
                reasoning_steps.append("Corrected System 1 output")
                effort += 0.3

        effort = min(1.0, effort + task.complexity * 0.5 + (1 - task.familiarity) * 0.3)
        confidence = 0.7 + effort * 0.3

        return System2Output(
            response=response,
            confidence=confidence,
            reasoning_steps=reasoning_steps,
            rules_applied=rules_applied,
            effort_expended=effort,
            processing_time=(datetime.now() - start).total_seconds() * 1000,
        )

    def _select_strategy(self, task: CognitiveTask) -> str:
        if task.domain == "logic":
            return "logical_deduction"
        elif task.domain == "probability":
            return "probabilistic_reasoning"
        elif task.domain == "causal":
            return "causal_reasoning"
        elif task.domain == "analogical":
            return "analogical_reasoning"
        return "logical_deduction"

    def _rule_applicable(self, rule_name: str, task: CognitiveTask) -> bool:
        return True

    def _check_consistency(self, sys1_response: Any, sys2_response: Any) -> bool:
        return str(sys1_response) == str(sys2_response)

    def _logical_deduction(self, task: CognitiveTask) -> str:
        return "logical_deduction_result"

    def _probabilistic_reasoning(self, task: CognitiveTask) -> str:
        return "probabilistic_reasoning_result"

    def _causal_reasoning(self, task: CognitiveTask) -> str:
        return "causal_reasoning_result"

    def _analogical_reasoning(self, task: CognitiveTask) -> str:
        return "analogical_reasoning_result"

    def _counterfactual_reasoning(self, task: CognitiveTask) -> str:
        return "counterfactual_reasoning_result"


class DualProcessController:
    """Controls switching between System 1 and System 2."""

    def __init__(self):
        self.system1 = System1Processor()
        self.system2 = System2Processor()
        self.current_system = ThinkingSystem.SYSTEM_1
        self.intervention_threshold = 0.5

    def process(self, task: CognitiveTask) -> Dict[str, Any]:
        """Process task using appropriate system."""
        # Initial System 1 processing
        sys1_output = self.system1.process(task)

        # Check if System 2 intervention needed
        if self._should_intervene(task, sys1_output):
            sys2_output = self.system2.process(task, sys1_output)
            final_response = sys2_output.response
            confidence = sys2_output.confidence
            system_used = ThinkingSystem.SYSTEM_2
            details = {
                "system1": sys1_output.__dict__,
                "system2": sys2_output.__dict__,
            }
        else:
            final_response = sys1_output.response
            confidence = sys1_output.confidence
            system_used = ThinkingSystem.SYSTEM_1
            details = {"system1": sys1_output.__dict__}

        return {
            "response": final_response,
            "confidence": confidence,
            "system_used": system_used.value,
            "details": details,
        }

    def _should_intervene(self, task: CognitiveTask, sys1_output: System1Output) -> bool:
        """Determine if System 2 should intervene."""
        intervention_score = 0.0

        # Low familiarity -> need analysis
        intervention_score += (1 - task.familiarity) * 0.3

        # High complexity -> need analysis
        intervention_score += task.complexity * 0.3

        # High stakes -> need analysis
        intervention_score += task.stakes * 0.2

        # High required accuracy -> need analysis
        intervention_score += task.required_accuracy * 0.2

        # Time pressure -> favor System 1
        intervention_score -= task.time_pressure * 0.3

        # Low confidence in System 1 -> intervene
        intervention_score += (1 - sys1_output.confidence) * 0.3

        # Biases triggered -> intervene
        intervention_score += len(sys1_output.biases_triggered) * 0.15

        return intervention_score > self.intervention_threshold


class DualProcessManager:
    """Manager for Dual Process Theory implementation."""

    def __init__(self):
        self.controller = DualProcessController()
        self.stats = {"system1": 0, "system2": 0, "interventions": 0}

    def process(self, task: CognitiveTask) -> Dict[str, Any]:
        result = self.controller.process(task)

        if result["system_used"] == "system_1":
            self.stats["system1"] += 1
        else:
            self.stats["system2"] += 1
            self.stats["interventions"] += 1

        return result

    def add_rule(self, name: str, rule_fn: Callable):
        self.controller.system2.add_rule(name, rule_fn)

    def get_stats(self) -> Dict:
        total = self.stats["system1"] + self.stats["system2"]
        return {
            **self.stats,
            "system1_pct": self.stats["system1"] / max(total, 1),
            "system2_pct": self.stats["system2"] / max(total, 1),
        }


# Tool integration
class DualProcessTools:
    """Tools for agent integration."""

    def __init__(self, manager: DualProcessManager):
        self.manager = manager

    async def process_task(
        self,
        description: str,
        complexity: float,
        familiarity: float,
        time_pressure: float,
        stakes: float,
        required_accuracy: float,
        domain: str = "",
    ) -> Dict:
        task = CognitiveTask(
            task_id=str(uuid.uuid4())[:8],
            description=description,
            complexity=complexity,
            familiarity=familiarity,
            time_pressure=time_pressure,
            stakes=stakes,
            required_accuracy=required_accuracy,
            domain=domain,
        )
        result = self.manager.process(task)
        return {"success": True, **result}

    async def get_stats(self) -> Dict:
        return {"success": True, "stats": self.manager.get_stats()}

    async def add_rule(self, name: str, rule_code: str) -> Dict:
        # Would parse and add rule
        return {"success": True, "rule": name}


__all__ = [
    "ThinkingSystem",
    "CognitiveTask",
    "System1Output",
    "System2Output",
    "System1Processor",
    "System2Processor",
    "DualProcessController",
    "DualProcessManager",
    "DualProcessTools",
]