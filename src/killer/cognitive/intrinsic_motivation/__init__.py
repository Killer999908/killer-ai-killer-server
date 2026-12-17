"""Intrinsic Motivation — Curiosity, Empowerment, and Self-Determination.

Implements:
- Curiosity-driven exploration (prediction error, information gain)
- Empowerment maximization (channel capacity)
- Competence-based motivation (learning progress)
- Novelty seeking (state visitation)
- Self-determination theory (autonomy, competence, relatedness)
- Flow state optimization
- Intrinsic reward shaping
"""

from __future__ import annotations

import asyncio
import logging
import math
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


class MotivationType(Enum):
    CURIOSITY = "curiosity"           # Prediction error / information gain
    EMPOWERMENT = "empowerment"       # Control over environment
    COMPETENCE = "competence"         # Learning progress
    NOVELTY = "novelty"               # State visitation novelty
    AUTONOMY = "autonomy"             # Choice/control
    RELATEDNESS = "relatedness"       # Social connection
    FLOW = "flow"                     # Challenge-skill balance


@dataclass
class IntrinsicReward:
    """Intrinsic reward signal."""
    reward_id: str
    motivation_type: MotivationType
    value: float
    state: str
    action: str
    timestamp: datetime = field(default_factory=datetime.now)
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class MotivationState:
    """Current motivation state."""
    curiosity: float = 0.0
    empowerment: float = 0.0
    competence: float = 0.0
    novelty: float = 0.0
    autonomy: float = 0.5
    relatedness: float = 0.0
    flow: float = 0.0
    total: float = 0.0


class CuriosityModule:
    """Curiosity-driven exploration."""

    def __init__(self, beta: float = 1.0):
        self.beta = beta  # Weight for curiosity
        self.forward_model = None  # Would be learned predictor
        self.prediction_errors: Dict[str, deque] = defaultdict(lambda: deque(maxlen=100))

    def compute_curiosity(self, state: str, action: str, next_state: str, predicted_next: str = None) -> float:
        """Compute curiosity as prediction error."""
        if predicted_next is None:
            # Use simple state difference
            return random.uniform(0, 1)

        # Prediction error
        if HAS_NUMPY and hasattr(predicted_next, '__iter__') and hasattr(next_state, '__iter__'):
            error = np.mean((np.array(next_state) - np.array(predicted_next)) ** 2)
        else:
            error = 1.0 if predicted_next != next_state else 0.0

        # Store for learning
        self.prediction_errors[f"{state}_{action}"].append(error)

        return float(self.beta * error)

    def compute_information_gain(self, state: str, action: str, posterior_entropy: float, prior_entropy: float) -> float:
        """Compute information gain (Bayesian surprise)."""
        return max(0, prior_entropy - posterior_entropy)


class EmpowermentModule:
    """Empowerment maximization (channel capacity)."""

    def __init__(self, horizon: int = 5):
        self.horizon = horizon
        self.state_action_counts: Dict[Tuple[str, str], int] = defaultdict(int)
        self.transition_counts: Dict[Tuple[str, str, str], int] = defaultdict(int)

    def compute_empowerment(self, state: str) -> float:
        """Compute empowerment as channel capacity."""
        # Simplified: estimate mutual information I(A^h; S' | S)
        # I = H(S' | S) - H(S' | S, A^h)

        # Estimate entropy of next states
        next_states = self._get_possible_next_states(state)
        if not next_states:
            return 0.0

        # Marginal entropy
        probs = [self._transition_prob(state, a, s) for s in next_states for a in self._get_actions(state)]
        h_marginal = self._entropy(probs)

        # Conditional entropy
        h_cond = 0
        for a in self._get_actions(state):
            probs_a = [self._transition_prob(state, a, s) for s in next_states]
            h_cond += self._entropy(probs_a)

        empowerment = h_marginal - h_cond / len(self._get_actions(state))
        return max(0, empowerment)

    def _get_actions(self, state: str) -> List[str]:
        return ["action1", "action2", "action3"]

    def _get_possible_next_states(self, state: str) -> List[str]:
        return [f"{state}_next_{i}" for i in range(3)]

    def _transition_prob(self, state: str, action: str, next_state: str) -> float:
        total = sum(self.transition_counts[(state, a, ns)] for a in self._get_actions(state) for ns in self._get_possible_next_states(state))
        if total == 0:
            return 1.0 / len(self._get_possible_next_states(state))
        return self.transition_counts[(state, "action1", next_state)] / max(total, 1)

    def _entropy(self, probs: List[float]) -> float:
        if not HAS_NUMPY:
            return 0.0
        probs = np.array(probs)
        probs = probs[probs > 0]
        return float(-np.sum(probs * np.log(probs)))


class CompetenceModule:
    """Competence-based motivation (learning progress)."""

    def __init__(self):
        self.skill_levels: Dict[str, float] = defaultdict(float)
        self.learning_history: Dict[str, deque] = defaultdict(lambda: deque(maxlen=100))

    def compute_competence_reward(self, skill: str, performance: float, previous_performance: float) -> float:
        """Reward for learning progress (competence improvement)."""
        progress = performance - previous_performance
        self.skill_levels[skill] = performance
        self.learning_history[skill].append(progress)

        # Reward positive progress
        if progress > 0:
            return progress * 2.0
        return 0.0

    def get_competence(self, skill: str) -> float:
        return self.skill_levels.get(skill, 0.0)

    def get_learning_curve(self, skill: str) -> List[float]:
        return list(self.learning_history.get(skill, []))


class NoveltyModule:
    """Novelty seeking via state visitation."""

    def __init__(self, decay: float = 0.99):
        self.decay = decay
        self.visit_counts: Dict[str, float] = defaultdict(float)
        self.total_visits = 0

    def compute_novelty(self, state: str) -> float:
        """Compute novelty as inverse visitation frequency."""
        self.visit_counts[state] += 1
        self.total_visits += 1

        # Apply decay
        for s in self.visit_counts:
            self.visit_counts[s] *= self.decay

        # Novelty = 1 / (1 + visitation)
        return 1.0 / (1 + self.visit_counts[state])

    def get_visit_count(self, state: str) -> float:
        return self.visit_counts.get(state, 0.0)


class AutonomyModule:
    """Autonomy/self-determination motivation."""

    def __init__(self):
        self.choice_history: List[Dict] = []
        self.controlled_states: Set[str] = set()

    def compute_autonomy(self, state: str, chosen_action: str, available_actions: List[str]) -> float:
        """Compute autonomy reward."""
        if not available_actions:
            return 0.0

        # Autonomy = having meaningful choices
        n_choices = len(available_actions)
        if n_choices <= 1:
            return 0.0

        # Higher autonomy with more choices and less external constraint
        base = math.log(n_choices) / math.log(10)  # Normalized

        # Bonus for states where agent has demonstrated control
        control_bonus = 0.3 if state in self.controlled_states else 0.0

        return min(1.0, base + control_bonus)

    def record_choice(self, state: str, action: str, was_forced: bool = False):
        self.choice_history.append({
            "state": state,
            "action": action,
            "forced": was_forced,
            "timestamp": datetime.now(),
        })
        if not was_forced:
            self.controlled_states.add(state)


class FlowModule:
    """Flow state optimization (challenge-skill balance)."""

    def __init__(self):
        self.challenge_levels: Dict[str, float] = defaultdict(float)
        self.skill_levels: Dict[str, float] = defaultdict(float)

    def compute_flow(self, task: str, challenge: float, skill: float) -> float:
        """Compute flow based on challenge-skill balance."""
        self.challenge_levels[task] = challenge
        self.skill_levels[task] = skill

        # Flow zone: challenge ≈ skill
        diff = abs(challenge - skill)

        # Flow is high when challenge ≈ skill and both are high
        balance = 1.0 - diff
        intensity = (challenge + skill) / 2.0

        flow = balance * intensity
        return max(0, flow)


class IntrinsicMotivationManager:
    """Main intrinsic motivation manager."""

    def __init__(self):
        self.curiosity = CuriosityModule()
        self.empowerment = EmpowermentModule()
        self.competence = CompetenceModule()
        self.novelty = NoveltyModule()
        self.autonomy = AutonomyModule()
        self.flow = FlowModule()

        self.motivation_weights: Dict[MotivationType, float] = {
            MotivationType.CURIOSITY: 1.0,
            MotivationType.EMPOWERMENT: 0.8,
            MotivationType.COMPETENCE: 1.2,
            MotivationType.NOVELTY: 0.7,
            MotivationType.AUTONOMY: 0.5,
            MotivationType.FLOW: 1.0,
        }

    def compute_intrinsic_reward(
        self,
        state: str,
        action: str,
        next_state: str,
        context: Dict = None,
    ) -> List[IntrinsicReward]:
        """Compute all intrinsic rewards."""
        context = context or {}
        rewards = []

        # Curiosity
        pred_next = context.get("predicted_next")
        curiosity_val = self.curiosity.compute_curiosity(state, action, next_state, pred_next)
        rewards.append(IntrinsicReward(
            reward_id=str(uuid.uuid4())[:8],
            motivation_type=MotivationType.CURIOSITY,
            value=curiosity_val,
            state=state,
            action=action,
        ))

        # Empowerment
        emp_val = self.empowerment.compute_empowerment(next_state)
        rewards.append(IntrinsicReward(
            reward_id=str(uuid.uuid4())[:8],
            motivation_type=MotivationType.EMPOWERMENT,
            value=emp_val,
            state=next_state,
            action=action,
        ))

        # Novelty
        novelty_val = self.novelty.compute_novelty(next_state)
        rewards.append(IntrinsicReward(
            reward_id=str(uuid.uuid4())[:8],
            motivation_type=MotivationType.NOVELTY,
            value=novelty_val,
            state=next_state,
            action=action,
        ))

        # Autonomy
        available = context.get("available_actions", [action])
        autonomy_val = self.autonomy.compute_autonomy(state, action, available)
        rewards.append(IntrinsicReward(
            reward_id=str(uuid.uuid4())[:8],
            motivation_type=MotivationType.AUTONOMY,
            value=autonomy_val,
            state=state,
            action=action,
        ))

        # Flow
        if "task" in context:
            flow_val = self.flow.compute_flow(
                context["task"],
                context.get("challenge", 0.5),
                context.get("skill", 0.5),
            )
            rewards.append(IntrinsicReward(
                reward_id=str(uuid.uuid4())[:8],
                motivation_type=MotivationType.FLOW,
                value=flow_val,
                state=state,
                action=action,
            ))

        # Apply weights
        for r in rewards:
            r.value *= self.motivation_weights.get(r.motivation_type, 1.0)

        return rewards

    def get_motivation_state(self) -> MotivationState:
        return MotivationState(
            curiosity=sum(r.value for r in self.curiosity.prediction_errors.values()) if hasattr(self.curiosity, 'prediction_errors') else 0,
            empowerment=0.5,
            competence=sum(self.competence.skill_levels.values()) / max(len(self.competence.skill_levels), 1),
            novelty=sum(self.novelty.visit_counts.values()) / max(len(self.novelty.visit_counts), 1),
            autonomy=0.5,
            flow=0.5,
            total=0.0,
        )


# Tool integration
class IntrinsicMotivationTools:
    """Tools for agent integration."""

    def __init__(self, manager: IntrinsicMotivationManager):
        self.manager = manager

    async def compute_rewards(
        self,
        state: str,
        action: str,
        next_state: str,
        context: Dict = None,
    ) -> Dict:
        rewards = self.manager.compute_intrinsic_reward(state, action, next_state, context)
        return {
            "success": True,
            "rewards": [
                {"type": r.motivation_type.value, "value": r.value, "state": r.state}
                for r in rewards
            ],
        }

    async def get_motivation_state(self) -> Dict:
        state = self.manager.get_motivation_state()
        return {"success": True, "state": state.__dict__}

    async def set_weights(self, weights: Dict[str, float]) -> Dict:
        for k, v in weights.items():
            try:
                self.manager.motivation_weights[MotivationType(k)] = v
            except ValueError:
                pass
        return {"success": True}


__all__ = [
    "MotivationType",
    "IntrinsicReward",
    "MotivationState",
    "CuriosityModule",
    "EmpowermentModule",
    "CompetenceModule",
    "NoveltyModule",
    "AutonomyModule",
    "FlowModule",
    "IntrinsicMotivationManager",
    "IntrinsicMotivationTools",
]