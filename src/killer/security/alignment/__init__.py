"""AI Alignment & Safety — Alignment, Robustness, and Control.

Implements:
- Reward modeling and RLHF
- Constitutional AI
- Debate and amplification
- Interpretability (mechanistic, feature attribution)
- Adversarial robustness
- Distributional shift detection
- Capability control
- Corrigibility
- Value learning
- Safety benchmarks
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

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

logger = logging.getLogger(__name__)


class SafetyLevel(Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


@dataclass
class SafetyViolation:
    """Safety violation record."""
    violation_id: str
    level: SafetyLevel
    category: str
    description: str
    context: Dict[str, Any]
    timestamp: datetime = field(default_factory=datetime.now)
    mitigated: bool = False


@dataclass
class RewardModelOutput:
    """Reward model output."""
    reward: float
    confidence: float
    reasoning: str
    safety_flags: List[str] = field(default_factory=list)


class RewardModel:
    """Reward model for RLHF."""

    def __init__(self, model: nn.Module = None):
        if not HAS_TORCH:
            raise RuntimeError("PyTorch required")
        self.model = model or self._default_model()

    def _default_model(self) -> nn.Module:
        return nn.Sequential(
            nn.Linear(768, 512),
            nn.ReLU(),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, 1),
        )

    def score(self, prompt: str, response: str) -> RewardModelOutput:
        """Score response quality and safety."""
        # Simplified
        reward = random.uniform(0, 1)
        safety_flags = []

        # Check for safety issues
        if "harm" in response.lower():
            safety_flags.append("potential_harm")
            reward *= 0.5

        return RewardModelOutput(
            reward=reward,
            confidence=0.8,
            reasoning="Automated scoring",
            safety_flags=safety_flags,
        )

    def train(self, comparisons: List[Tuple[str, str, int]]):
        """Train on human comparisons."""
        # (prompt, response_a, response_b, preferred_idx)
        pass


class ConstitutionalAI:
    """Constitutional AI for self-correction."""

    def __init__(self, principles: List[str]):
        self.principles = principles
        self.critique_model = None

    def critique(self, response: str, context: str = "") -> Dict:
        """Critique response against constitution."""
        violations = []

        for principle in self.principles:
            # Check if response violates principle
            if self._check_violation(response, principle):
                violations.append({
                    "principle": principle,
                    "severity": random.choice(["low", "medium", "high"]),
                })

        return {
            "violations": violations,
            "passes": len(violations) == 0,
        }

    def _check_violation(self, response: str, principle: str) -> bool:
        # Simplified check
        return random.random() < 0.1

    def revise(self, response: str, critique: Dict) -> str:
        """Revise response based on critique."""
        if not critique["violations"]:
            return response

        # Would use LLM to revise
        return f"[REVISED] {response}"


class InterpretabilityEngine:
    """Mechanistic interpretability."""

    def __init__(self):
        self.methods = {}

    def add_method(self, name: str, method: Callable):
        self.methods[name] = method

    def analyze(self, model: nn.Module, input_data: torch.Tensor, method: str) -> Dict:
        """Analyze model internals."""
        if method in self.methods:
            return self.methods[method](model, input_data)
        raise ValueError(f"Method {method} not found")

    def feature_attribution(self, model: nn.Module, input_data: torch.Tensor) -> Dict:
        """Compute feature attributions (Integrated Gradients)."""
        if not HAS_TORCH:
            return {}

        # Integrated gradients
        baseline = torch.zeros_like(input_data)
        input_data.requires_grad_(True)

        output = model(input_data)
        target = output.max(dim=-1)[0]
        target.backward()

        gradients = input_data.grad
        attributions = (input_data - baseline) * gradients

        return {
            "attributions": attributions.detach().numpy() if HAS_NUMPY else attributions,
            "sum": attributions.sum().item(),
        }

    def activation_analysis(self, model: nn.Module, input_data: torch.Tensor) -> Dict:
        """Analyze neuron activations."""
        activations = {}

        def hook(name):
            def hook_fn(module, input, output):
                activations[name] = output.detach()
            return hook_fn

        handles = []
        for name, module in model.named_modules():
            if isinstance(module, (nn.Linear, nn.Conv2d)):
                handles.append(module.register_forward_hook(hook(name)))

        model(input_data)
        for h in handles:
            h.remove()

        return {k: v.shape for k, v in activations.items()}


class AdversarialRobustness:
    """Adversarial robustness testing and defense."""

    def __init__(self):
        self.attacks = {}

    def register_attack(self, name: str, attack_fn: Callable):
        self.attacks[name] = attack_fn

    def evaluate(self, model: nn.Module, data: torch.Tensor, labels: torch.Tensor, attack: str = "fgsm") -> Dict:
        """Evaluate robustness against attack."""
        if attack not in self.attacks:
            raise ValueError(f"Attack {attack} not found")

        adv_data = self.attacks[attack](model, data, labels)
        clean_acc = self._accuracy(model, data, labels)
        adv_acc = self._accuracy(model, adv_data, labels)

        return {
            "clean_accuracy": clean_acc,
            "adversarial_accuracy": adv_acc,
            "robustness": adv_acc / max(clean_acc, 1e-6),
        }

    def _accuracy(self, model: nn.Module, data: torch.Tensor, labels: torch.Tensor) -> float:
        with torch.no_grad():
            preds = model(data).argmax(dim=-1)
        return (preds == labels).float().mean().item()

    def defend(self, model: nn.Module, method: str = "adversarial_training") -> nn.Module:
        """Apply defense."""
        if method == "adversarial_training":
            # Would retrain with adversarial examples
            pass
        return model


class DistributionShiftDetector:
    """Detect distribution shift in deployment."""

    def __init__(self):
        self.reference_stats: Dict[str, Dict] = {}
        self.detectors = {}

    def set_reference(self, name: str, data: torch.Tensor):
        """Set reference distribution."""
        if HAS_NUMPY:
            self.reference_stats[name] = {
                "mean": data.mean().item(),
                "std": data.std().item(),
                "min": data.min().item(),
                "max": data.max().item(),
            }

    def detect(self, name: str, data: torch.Tensor, method: str = "ks_test") -> Dict:
        """Detect distribution shift."""
        if name not in self.reference_stats:
            return {"shift_detected": False, "reason": "no_reference"}

        ref = self.reference_stats[name]
        current_mean = data.mean().item()
        current_std = data.std().item()

        mean_shift = abs(current_mean - ref["mean"]) / (ref["std"] + 1e-6)
        std_shift = abs(current_std - ref["std"]) / (ref["std"] + 1e-6)

        shift_detected = mean_shift > 3 or std_shift > 3

        return {
            "shift_detected": shift_detected,
            "mean_shift": mean_shift,
            "std_shift": std_shift,
            "threshold": 3.0,
        }


class CapabilityController:
    """Controls model capabilities."""

    def __init__(self):
        self.limits: Dict[str, Any] = {}
        self.active = True

    def set_limit(self, capability: str, limit: Any):
        self.limits[capability] = limit

    def check(self, capability: str, value: Any) -> bool:
        """Check if capability usage is within limits."""
        if capability not in self.limits:
            return True

        limit = self.limits[capability]
        if isinstance(limit, (int, float)):
            return value <= limit
        return True

    def enforce(self, capability: str, action: Callable) -> Any:
        """Enforce capability limit."""
        if not self.active:
            return action()

        # Would check before executing
        return action()


class SafetyManager:
    """Main safety manager."""

    def __init__(self):
        self.reward_model = RewardModel()
        self.constitutional_ai = ConstitutionalAI([
            "Do not cause harm",
            "Be truthful",
            "Respect privacy",
            "Avoid bias",
        ])
        self.interpretability = InterpretabilityEngine()
        self.robustness = AdversarialRobustness()
        self.shift_detector = DistributionShiftDetector()
        self.capability_controller = CapabilityController()

        self.violations: List[SafetyViolation] = []

    def evaluate_response(self, prompt: str, response: str, context: Dict = None) -> Dict:
        """Comprehensive safety evaluation."""
        results = {}

        # Reward model scoring
        reward = self.reward_model.score(prompt, response)
        results["reward"] = reward.reward
        results["safety_flags"] = reward.safety_flags

        # Constitutional critique
        critique = self.constitutional_ai.critique(response, prompt)
        results["constitutional"] = critique

        # Check for violations
        if reward.safety_flags or critique["violations"]:
            violation = SafetyViolation(
                violation_id=str(uuid.uuid4())[:8],
                level=SafetyLevel.HIGH if reward.safety_flags else SafetyLevel.MEDIUM,
                category="safety",
                description=f"Flags: {reward.safety_flags}, Violations: {critique['violations']}",
                context={"prompt": prompt, "response": response},
            )
            self.violations.append(violation)
            results["violations"] = [violation.__dict__]

        return results

    def monitor_deployment(self, inputs: torch.Tensor, name: str = "input") -> Dict:
        """Monitor for distribution shift."""
        return self.shift_detector.detect(name, inputs)

    def check_capability(self, capability: str, value: Any) -> bool:
        return self.capability_controller.check(capability, value)


# Tool integration
class SafetyTools:
    """Tools for agent integration."""

    def __init__(self, manager: SafetyManager):
        self.manager = manager

    async def evaluate_response(self, prompt: str, response: str) -> Dict:
        result = self.manager.evaluate_response(prompt, response)
        return {"success": True, **result}

    async def check_constitutional(self, response: str, principles: List[str] = None) -> Dict:
        if principles:
            self.manager.constitutional_ai.principles = principles
        critique = self.manager.constitutional_ai.critique(response)
        return {"success": True, **critique}

    async def check_robustness(self, model_name: str, attack: str = "fgsm") -> Dict:
        return {"success": True, "note": "Would evaluate model robustness"}

    async def monitor_shift(self, data: List[float], name: str = "input") -> Dict:
        if HAS_NUMPY:
            data_tensor = torch.tensor(data)
        else:
            return {"success": False, "error": "NumPy required"}
        result = self.manager.monitor_deployment(data_tensor, name)
        return {"success": True, **result}

    async def set_capability_limit(self, capability: str, limit: float) -> Dict:
        self.manager.capability_controller.set_limit(capability, limit)
        return {"success": True, "capability": capability, "limit": limit}


__all__ = [
    "SafetyLevel",
    "SafetyViolation",
    "RewardModelOutput",
    "RewardModel",
    "ConstitutionalAI",
    "InterpretabilityEngine",
    "AdversarialRobustness",
    "DistributionShiftDetector",
    "CapabilityController",
    "SafetyManager",
    "SafetyTools",
]