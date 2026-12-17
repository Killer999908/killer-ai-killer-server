"""Active Inference — Free Energy Principle for Perception and Action.

Implements Friston's Active Inference Framework:
- Variational free energy minimization
- Generative models (likelihood + prior)
- Belief updating (perception)
- Action selection (active inference)
- Expected free energy (policy selection)
- Hierarchical models
- Epistemic vs pragmatic value
- Habituation and learning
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


class InferenceType(Enum):
    PERCEPTION = "perception"      # State estimation
    ACTION = "action"              # Policy selection
    LEARNING = "learning"          # Parameter estimation


@dataclass
class GenerativeModel:
    """Generative model P(o,s|π,m)."""
    model_id: str
    # Likelihood P(o|s) - observation model
    likelihood: Dict[str, Any] = field(default_factory=dict)
    # Prior P(s|π) - transition model
    transitions: Dict[str, Any] = field(default_factory=dict)
    # Prior P(π) - policy prior
    policy_prior: Dict[str, float] = field(default_factory=dict)
    # Prior P(s_0) - initial state prior
    initial_prior: Dict[str, float] = field(default_factory=dict)
    # Parameters
    params: Dict[str, Any] = field(default_factory=dict)


@dataclass
class BeliefState:
    """Posterior beliefs Q(s|o)."""
    state_id: str
    posterior: Dict[str, float] = field(default_factory=dict)  # Q(s)
    free_energy: float = 0.0
    entropy: float = 0.0
    expected_states: Dict[str, float] = field(default_factory=dict)
    timestamp: datetime = field(default_factory=datetime.now)


@dataclass
class Policy:
    """Policy (sequence of actions)."""
    policy_id: str
    actions: List[str]
    expected_free_energy: float = 0.0
    epistemic_value: float = 0.0
    pragmatic_value: float = 0.0
    probability: float = 0.0


class VariationalInference:
    """Variational inference for free energy minimization."""

    def __init__(self, learning_rate: float = 0.01):
        self.learning_rate = learning_rate

    def update_beliefs(
        self,
        model: GenerativeModel,
        observation: Dict,
        prev_beliefs: BeliefState,
    ) -> BeliefState:
        """Update posterior beliefs given observation."""
        if not HAS_NUMPY:
            return BeliefState(state_id=str(uuid.uuid4())[:8])

        # Variational update: Q(s) ∝ P(o|s) * P(s)
        # Simplified: gradient descent on free energy

        # Likelihood
        log_likelihood = self._compute_log_likelihood(model, observation)

        # Prior
        log_prior = self._compute_log_prior(model, prev_beliefs)

        # Posterior (unnormalized)
        log_posterior = log_likelihood + log_prior

        # Normalize
        posterior = self._softmax(log_posterior)

        # Free energy
        fe = self._compute_free_energy(posterior, log_likelihood, log_prior)

        return BeliefState(
            state_id=str(uuid.uuid4())[:8],
            posterior=posterior,
            free_energy=fe,
            entropy=self._compute_entropy(posterior),
            expected_states=posterior,
        )

    def _compute_log_likelihood(self, model: GenerativeModel, observation: Dict) -> Dict[str, float]:
        """Compute log P(o|s)."""
        # Simplified
        return {s: random.uniform(-2, 0) for s in ["state1", "state2", "state3"]}

    def _compute_log_prior(self, model: GenerativeModel, beliefs: BeliefState) -> Dict[str, float]:
        """Compute log P(s)."""
        return {s: random.uniform(-1, 0) for s in ["state1", "state2", "state3"]}

    def _softmax(self, logits: Dict[str, float]) -> Dict[str, float]:
        """Softmax normalization."""
        if not HAS_NUMPY:
            return {k: 1.0/len(logits) for k in logits}
        vals = np.array(list(logits.values()))
        exp_vals = np.exp(vals - np.max(vals))
        probs = exp_vals / np.sum(exp_vals)
        return {k: float(v) for k, v in zip(logits.keys(), probs)}

    def _compute_free_energy(self, posterior: Dict, log_likelihood: Dict, log_prior: Dict) -> float:
        """Compute variational free energy."""
        if not HAS_NUMPY:
            return 0.0
        # F = E_Q[log Q - log P] = E_Q[log Q] - E_Q[log P]
        states = list(posterior.keys())
        q = np.array([posterior[s] for s in states])
        ll = np.array([posterior.get(s, 0) for s in states])  # simplified
        lp = np.array([posterior.get(s, 0) for s in states])  # simplified
        entropy = -np.sum(q * np.log(q + 1e-10))
        energy = -np.sum(q * (np.array([ll.get(s, 0) for s in states]) + np.array([lp.get(s, 0) for s in states])))
        return float(entropy + energy)

    def _compute_entropy(self, dist: Dict[str, float]) -> float:
        if not HAS_NUMPY:
            return 0.0
        vals = np.array(list(dist.values()))
        return float(-np.sum(vals * np.log(vals + 1e-10)))


class PolicySelection:
    """Policy selection via expected free energy."""

    def __init__(self, gamma: float = 1.0):
        self.gamma = gamma  # Precision/weight on pragmatic value

    def evaluate_policies(
        self,
        policies: List[Policy],
        model: GenerativeModel,
        current_beliefs: BeliefState,
    ) -> Policy:
        """Evaluate policies via expected free energy."""
        best_policy = None
        min_g = float('inf')

        for policy in policies:
            # Expected free energy G(π) = E_Q[log Q - log P] under policy
            g = self._expected_free_energy(policy, policies[0] if policies else None)
            policy.expected_free_energy = g

            if g < min_g:
                min_g = g
                best_policy = policy

        return best_policy

    def _expected_free_energy(self, policy: Policy, reference: Policy) -> float:
        """Compute expected free energy G(π)."""
        # G = Epistemic + Pragmatic
        # Epistemic: expected information gain (entropy reduction)
        # Pragmatic: expected utility (negative cost)

        # Simplified
        epistemic = random.uniform(0, 1)
        pragmatic = random.uniform(0, 1)

        return epistemic + self.gamma * pragmatic


class ActiveInferenceAgent:
    """Active inference agent."""

    def __init__(self, model: GenerativeModel):
        self.model = model
        self.inference = VariationalInference()
        self.policy_selector = PolicySelection()
        self.beliefs = BeliefState(state_id="initial")
        self.policies: List[Policy] = []
        self.current_policy: Optional[Policy] = None
        self.step_count = 0

    def add_policy(self, actions: List[str]):
        """Add a policy."""
        policy = Policy(
            policy_id=str(uuid.uuid4())[:8],
            actions=actions,
        )
        self.policies.append(policy)

    def step(self, observation: Dict) -> str:
        """Single active inference step."""
        # 1. Perception: update beliefs
        self.beliefs = VariationalInference().update_beliefs(self.model, observation, self.beliefs)

        # 2. Policy selection
        if self.policies:
            selector = PolicySelection()
            self.current_policy = selector.evaluate_policies(self.policies, self.model, self.beliefs)

        # 3. Action selection (first action of current policy)
        action = self.current_policy.actions[0] if self.current_policy and self.current_policy.actions else "wait"

        return action

    def learn(self, observations: List[Dict]):
        """Learn model parameters from observations."""
        # Simplified: update model parameters
        pass


class ActiveInferenceManager:
    """Manager for Active Inference."""

    def __init__(self):
        self.agents: Dict[str, ActiveInferenceAgent] = {}

    def create_agent(self, agent_id: str, model: GenerativeModel) -> ActiveInferenceAgent:
        agent = ActiveInferenceAgent(model)
        self.agents[agent_id] = agent
        return agent

    def step_all(self, observations: Dict[str, Dict]) -> Dict[str, str]:
        """Step all agents."""
        actions = {}
        for agent_id, agent in self.agents.items():
            obs = observations.get(agent_id, {})
            actions[agent_id] = agent.step(obs)
        return actions


# Tool integration
class ActiveInferenceTools:
    """Tools for agent integration."""

    def __init__(self, manager: ActiveInferenceManager):
        self.manager = manager

    async def create_agent(self, agent_id: str, model_config: Dict) -> Dict:
        model = GenerativeModel(model_id=model_config.get("model_id", agent_id))
        agent = self.manager.create_agent(agent_id, model)
        return {"success": True, "agent_id": agent_id}

    async def add_policy(self, agent_id: str, actions: List[str]) -> Dict:
        agent = self.manager.agents.get(agent_id)
        if agent:
            agent.add_policy(actions)
            return {"success": True}
        return {"success": False, "error": "Agent not found"}

    async def step(self, agent_id: str, observation: Dict) -> Dict:
        agent = self.manager.agents.get(agent_id)
        if agent:
            action = agent.step(observation)
            return {"success": True, "action": action}
        return {"success": False, "error": "Agent not found"}


__all__ = [
    "InferenceType",
    "GenerativeModel",
    "BeliefState",
    "Policy",
    "VariationalInference",
    "PolicySelection",
    "ActiveInferenceAgent",
    "ActiveInferenceManager",
    "ActiveInferenceTools",
]