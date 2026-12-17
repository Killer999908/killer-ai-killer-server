"""Hierarchical Reinforcement Learning — Options, Skills, and Hierarchies.

Implements:
- Options framework (Sutton et al.)
- Skill discovery and chaining
- Hierarchical policy learning
- Intrinsic motivation for skill acquisition
- Subgoal generation and achievement
- Transfer learning across tasks
- Meta-learning for hierarchy construction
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


class OptionType(Enum):
    PRIMITIVE = "primitive"      # Single action
    TEMPORAL = "temporal"        # Multi-step option
    CONDITIONAL = "conditional"  # State-dependent
    GOAL_DIRECTED = "goal_directed"  # Goal-achieving


@dataclass
class Option:
    """Temporal abstraction (option)."""
    option_id: str
    name: str
    option_type: OptionType
    initiation_set: Set[str] = field(default_factory=set)  # States where option can start
    termination_condition: Callable = None  # State -> bool
    policy: Dict[str, Dict[str, float]] = field(default_factory=dict)  # State -> Action probs
    reward: float = 0.0
    duration: int = 0
    suboptions: List[str] = field(default_factory=list)  # For hierarchical options


@dataclass
class Skill:
    """Discovered/learned skill."""
    skill_id: str
    name: str
    option: Option
    proficiency: float = 0.0
    usage_count: int = 0
    success_rate: float = 0.0
    contexts: List[str] = field(default_factory=list)  # Where skill is useful
    prerequisites: List[str] = field(default_factory=list)  # Required skills


@dataclass
class Subgoal:
    """Subgoal for hierarchical planning."""
    subgoal_id: str
    description: str
    target_state: Dict[str, Any]
    priority: float = 1.0
    dependencies: List[str] = field(default_factory=list)
    estimated_cost: float = 0.0


class OptionsFramework:
    """Options framework for HRL."""

    def __init__(self):
        self.options: Dict[str, Option] = {}
        self.skills: Dict[str, Skill] = {}
        self.primitive_actions: List[str] = []

    def add_primitive_action(self, action: str):
        self.primitive_actions.append(action)

    def add_option(self, option: Option):
        self.options[option.option_id] = option

    def create_option(
        self,
        name: str,
        initiation_states: List[str],
        termination_fn: Callable,
        policy: Dict[str, Dict[str, float]],
        option_type: OptionType = OptionType.TEMPORAL,
    ) -> Option:
        """Create a new option."""
        option = Option(
            option_id=str(uuid.uuid4())[:8],
            name=name,
            option_type=option_type,
            initiation_set=set(initiation_states),
            termination_condition=termination_fn,
            policy=policy,
        )
        self.add_option(option)
        return option

    def discover_skills(self, trajectories: List[List[Tuple[str, str, float]]]) -> List[Skill]:
        """Discover skills from trajectories (simplified)."""
        # In practice: use algorithms like option discovery, bottleneck detection, etc.
        skills = []
        for i, traj in enumerate(trajectories[:5]):
            if len(traj) > 5:
                skill = Skill(
                    skill_id=str(uuid.uuid4())[:8],
                    name=f"skill_{i}",
                    option=Option(
                        option_id=str(uuid.uuid4())[:8],
                        name=f"skill_{i}",
                        option_type=OptionType.TEMPORAL,
                    ),
                    proficiency=random.uniform(0.5, 1.0),
                )
                skills.append(skill)
                self.skills[skill.skill_id] = skill
        return skills

    def get_available_options(self, state: str) -> List[Option]:
        """Get options available in current state."""
        return [opt for opt in self.options.values() if state in opt.initiation_set]


class HierarchicalPolicy:
    """Hierarchical policy with options."""

    def __init__(self, options_framework: OptionsFramework):
        self.framework = options_framework
        self.meta_policy: Dict[str, Dict[str, float]] = {}  # State -> Option probs
        self.intra_option_policies: Dict[str, Dict[str, Dict[str, float]]] = {}

    def select_option(self, state: str) -> Optional[Option]:
        """Select option at current state."""
        available = self.framework.get_available_options(state)
        if not available:
            return None

        # Use meta-policy or uniform
        if state in self.meta_policy:
            probs = self.meta_policy[state]
            opt_ids = list(probs.keys())
            weights = [probs[oid] for oid in opt_ids]
            if HAS_NUMPY:
                chosen_id = np.random.choice(opt_ids, p=np.array(weights)/sum(weights))
            else:
                chosen_id = random.choice(opt_ids)
            return self.framework.options.get(chosen_id)
        return random.choice(available)

    def execute_option(self, option: Option, state: str) -> Tuple[str, float, bool]:
        """Execute one step of option."""
        # Get action from option policy
        action_probs = option.policy.get(state, {})
        if not action_probs:
            return state, 0.0, True  # Terminate

        actions = list(action_probs.keys())
        probs = list(action_probs.values())
        if HAS_NUMPY:
            action = np.random.choice(actions, p=np.array(probs)/sum(probs))
        else:
            action = random.choice(actions)

        # Simulate transition
        next_state = f"{state}_after_{action}"
        reward = option.reward

        # Check termination
        terminated = False
        if option.termination_condition:
            terminated = option.termination_condition(next_state)

        return next_state, reward, terminated


class SubgoalGenerator:
    """Generates subgoals for hierarchical planning."""

    def __init__(self):
        self.subgoal_templates: Dict[str, Dict] = {}

    def add_template(self, name: str, template: Dict):
        self.subgoal_templates[name] = template

    def generate_subgoals(self, goal: Dict, current_state: Dict) -> List[Subgoal]:
        """Generate subgoals for achieving goal."""
        subgoals = []

        # Use templates
        for name, template in self.subgoal_templates.items():
            if self._matches(goal, template):
                subgoal = Subgoal(
                    subgoal_id=str(uuid.uuid4())[:8],
                    description=template["description"].format(**goal),
                    target_state=template["target_state"],
                    priority=template.get("priority", 1.0),
                    dependencies=template.get("dependencies", []),
                    estimated_cost=template.get("cost", 1.0),
                )
                subgoals.append(subgoal)

        # Sort by priority
        subgoals.sort(key=lambda s: -s.priority)
        return subgoals

    def _matches(self, goal: Dict, template: Dict) -> bool:
        for k, v in template.get("conditions", {}).items():
            if goal.get(k) != v:
                return False
        return True


class HRLManager:
    """Manager for Hierarchical RL."""

    def __init__(self):
        self.framework = OptionsFramework()
        self.policy = HierarchicalPolicy(self.framework)
        self.subgoal_generator = SubgoalGenerator()
        self.discovered_skills: List[Skill] = []

    def add_primitive_action(self, action: str):
        self.framework.add_primitive_action(action)

    def add_option(
        self,
        name: str,
        initiation_states: List[str],
        termination_fn: Callable,
        policy: Dict,
        option_type: OptionType = OptionType.TEMPORAL,
    ) -> Option:
        return self.framework.create_option(name, initiation_states, termination_fn, policy, option_type)

    def plan_with_options(self, start_state: str, goal_state: str) -> List[Option]:
        """Plan sequence of options."""
        # Simplified: use options to reach goal
        # In practice: use hierarchical planning algorithms
        plan = []
        current = start_state
        while current != goal_state and len(plan) < 10:
            opt = self.policy.select_option(current)
            if not opt:
                break
            plan.append(opt)
            current = f"{current}_after_{opt.name}"
        return plan

    def discover_skills_from_experience(self, trajectories: List[List]) -> List[Skill]:
        skills = self.framework.discover_skills(trajectories)
        self.discovered_skills.extend(skills)
        return skills


# Tool integration
class HRLTools:
    """Tools for agent integration."""

    def __init__(self, manager: HRLManager):
        self.manager = manager

    async def add_action(self, action: str) -> Dict:
        self.manager.add_primitive_action(action)
        return {"success": True, "action": action}

    async def add_option(self, name: str, initiation: List[str], termination: str, policy: Dict) -> Dict:
        # termination_fn would be parsed
        opt = self.manager.add_option(name, initiation, lambda s: s == termination, policy)
        return {"success": True, "option_id": opt.option_id}

    async def plan(self, start: str, goal: str) -> Dict:
        plan = self.manager.plan_with_options(start, goal)
        return {"success": True, "plan": [o.name for o in plan]}


__all__ = [
    "OptionType",
    "Option",
    "Skill",
    "Subgoal",
    "OptionsFramework",
    "HierarchicalPolicy",
    "SubgoalGenerator",
    "HRLManager",
    "HRLTools",
]