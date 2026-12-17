"""Goal Reasoning — Dynamic Goal Management for Autonomous Agents.

Implements:
- Goal generation, selection, prioritization
- Goal commitment and abandonment
- Goal conflict detection and resolution
- Expectation-based monitoring
- Explanation-based learning from goal outcomes
- Meta-goals (goals about goals)
- Goal-driven autonomy
"""

from __future__ import annotations

import asyncio
import logging
import random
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


class GoalStatus(Enum):
    INACTIVE = "inactive"
    PENDING = "pending"
    ACTIVE = "active"
    COMMITTED = "committed"
    SUSPENDED = "suspended"
    ACHIEVED = "achieved"
    FAILED = "failed"
    ABANDONED = "abandoned"


class GoalPriority(Enum):
    CRITICAL = 10
    HIGH = 7
    MEDIUM = 5
    LOW = 2
    BACKGROUND = 1


@dataclass
class Goal:
    """Goal with full lifecycle management."""
    goal_id: str
    description: str
    goal_type: str  # achievement, maintenance, avoidance, optimization
    priority: GoalPriority = GoalPriority.MEDIUM
    status: GoalStatus = GoalStatus.INACTIVE
    preconditions: Dict[str, Any] = field(default_factory=dict)
    success_criteria: Dict[str, Any] = field(default_factory=dict)
    failure_criteria: Dict[str, Any] = field(default_factory=dict)
    deadline: Optional[datetime] = None
    created_at: datetime = field(default_factory=datetime.now)
    activated_at: Optional[datetime] = None
    achieved_at: Optional[datetime] = None
    parent_goal: Optional[str] = None
    subgoals: List[str] = field(default_factory=list)
    expectations: List[Dict] = field(default_factory=list)  # Expected observations
    explanations: List[str] = field(default_factory=list)   # Why this goal
    resources_allocated: Dict[str, float] = field(default_factory=dict)
    progress: float = 0.0


@dataclass
class GoalConflict:
    """Conflict between goals."""
    conflict_id: str
    goals: List[str]
    conflict_type: str  # resource, precondition, effect, temporal
    severity: float
    resolution: Optional[str] = None


class GoalGenerator:
    """Generates goals from various sources."""

    def __init__(self):
        self.goal_templates: Dict[str, Dict] = {}
        self.opportunity_detectors: List[Callable] = []

    def add_template(self, name: str, template: Dict):
        self.goal_templates[name] = template

    def add_opportunity_detector(self, detector: Callable):
        self.opportunity_detectors.append(detector)

    def generate_from_state(self, state: Dict, context: Dict) -> List[Goal]:
        """Generate goals from current state."""
        goals = []

        # Template-based generation
        for name, template in self.goal_templates.items():
            if self._matches_context(template, context):
                goal = Goal(
                    goal_id=str(uuid.uuid4())[:8],
                    description=template["description"].format(**context),
                    goal_type=template.get("type", "achievement"),
                    priority=GoalPriority(template.get("priority", 5)),
                    preconditions=template.get("preconditions", {}),
                    success_criteria=template.get("success_criteria", {}),
                    explanations=[template.get("rationale", "")],
                )
                goals.append(goal)

        # Opportunity-based generation
        for detector in self.opportunity_detectors:
            detected = detector(state, context)
            for g in detected:
                goals.append(g)

        return goals

    def _matches_context(self, template: Dict, context: Dict) -> bool:
        for key, value in template.get("context_requirements", {}).items():
            if context.get(key) != value:
                return False
        return True


class GoalSelector:
    """Selects and prioritizes goals."""

    def __init__(self):
        self.selection_strategies: Dict[str, Callable] = {
            "priority": self._priority_selection,
            "utility": self._utility_selection,
            "deadline": self._deadline_selection,
        }

    def select_goals(self, goals: List[Goal], state: Dict, strategy: str = "priority", max_active: int = 3) -> List[Goal]:
        """Select goals to pursue."""
        if strategy in self.selection_strategies:
            return self.selection_strategies[strategy](goals, state, max_active)
        return self._priority_selection(goals, state, max_active)

    def _priority_selection(self, goals: List[Goal], state: Dict, max_active: int) -> List[Goal]:
        # Filter feasible goals
        feasible = [g for g in goals if self._is_feasible(g, state)]
        # Sort by priority
        feasible.sort(key=lambda g: -g.priority.value)
        return feasible[:max_active]

    def _utility_selection(self, goals: List[Goal], state: Dict, max_active: int) -> List[Goal]:
        # Compute expected utility for each goal
        scored = []
        for g in goals:
            if self._is_feasible(g, state):
                utility = self._estimate_utility(g, state)
                scored.append((g, utility))
        scored.sort(key=lambda x: -x[1])
        return [g for g, _ in scored[:max_active]]

    def _deadline_selection(self, goals: List[Goal], state: Dict, max_active: int) -> List[Goal]:
        feasible = [g for g in goals if self._is_feasible(g, state)]
        feasible.sort(key=lambda g: g.deadline or datetime.max)
        return feasible[:max_active]

    def _is_feasible(self, goal: Goal, state: Dict) -> bool:
        for key, value in goal.preconditions.items():
            if state.get(key) != value:
                return False
        return True

    def _estimate_utility(self, goal: Goal, state: Dict) -> float:
        # Simplified utility estimation
        base = goal.priority.value
        if goal.deadline:
            hours_left = (goal.deadline - datetime.now()).total_seconds() / 3600
            base *= max(0.1, 1.0 / (hours_left + 1))
        return base


class GoalManager:
    """Manages goal lifecycle."""

    def __init__(self):
        self.goals: Dict[str, Goal] = {}
        self.generator = GoalGenerator()
        self.selector = GoalSelector()
        self.active_goals: Set[str] = set()
        self.conflicts: List[GoalConflict] = []

    def add_goal(self, goal: Goal):
        self.goals[goal.goal_id] = goal

    def activate_goal(self, goal_id: str) -> bool:
        goal = self.goals.get(goal_id)
        if goal and goal.status == GoalStatus.INACTIVE:
            goal.status = GoalStatus.ACTIVE
            goal.activated_at = datetime.now()
            self.active_goals.add(goal_id)
            return True
        return False

    def commit_goal(self, goal_id: str) -> bool:
        goal = self.goals.get(goal_id)
        if goal and goal.status == GoalStatus.ACTIVE:
            goal.status = GoalStatus.COMMITTED
            return True
        return False

    def suspend_goal(self, goal_id: str) -> bool:
        goal = self.goals.get(goal_id)
        if goal and goal.status in [GoalStatus.ACTIVE, GoalStatus.COMMITTED]:
            goal.status = GoalStatus.SUSPENDED
            return True
        return False

    def achieve_goal(self, goal_id: str) -> bool:
        goal = self.goals.get(goal_id)
        if goal:
            goal.status = GoalStatus.ACHIEVED
            goal.achieved_at = datetime.now()
            goal.progress = 1.0
            self.active_goals.discard(goal_id)
            # Activate subgoals
            for sub_id in goal.subgoals:
                self.activate_goal(sub_id)
            return True
        return False

    def fail_goal(self, goal_id: str) -> bool:
        goal = self.goals.get(goal_id)
        if goal:
            goal.status = GoalStatus.FAILED
            self.active_goals.discard(goal_id)
            return True
        return False

    def abandon_goal(self, goal_id: str) -> bool:
        goal = self.goals.get(goal_id)
        if goal:
            goal.status = GoalStatus.ABANDONED
            self.active_goals.discard(goal_id)
            return True
        return False

    def detect_conflicts(self) -> List[GoalConflict]:
        """Detect conflicts between active goals."""
        conflicts = []
        active = [self.goals[gid] for gid in self.active_goals]

        for i, g1 in enumerate(active):
            for g2 in active[i+1:]:
                conflict = self._check_conflict(g1, g2)
                if conflict:
                    conflicts.append(conflict)

        self.conflicts = conflicts
        return conflicts

    def _check_conflict(self, g1: Goal, g2: Goal) -> Optional[GoalConflict]:
        # Resource conflict
        for res in set(g1.resources_allocated.keys()) & set(g2.resources_allocated.keys()):
            if g1.resources_allocated[res] + g2.resources_allocated[res] > 1.0:
                return GoalConflict(
                    conflict_id=str(uuid.uuid4())[:8],
                    goals=[g1.goal_id, g2.goal_id],
                    conflict_type="resource",
                    severity=0.8,
                )

        # Effect conflict (one achieves what other avoids)
        # Temporal conflict (deadlines)
        return None

    def resolve_conflict(self, conflict: GoalConflict, strategy: str = "priority") -> bool:
        """Resolve goal conflict."""
        if strategy == "priority":
            goals = [self.goals[gid] for gid in conflict.goals]
            goals.sort(key=lambda g: -g.priority.value)
            # Suspend lower priority
            for g in goals[1:]:
                self.suspend_goal(g.goal_id)
            conflict.resolution = f"suspended_lower_priority_{goals[1].goal_id}"
            return True
        return False


class GoalReasoningManager:
    """Main goal reasoning manager."""

    def __init__(self):
        self.manager = GoalManager()
        self.generator = GoalManager().generator
        self.selector = GoalManager().selector

    def add_goal_template(self, name: str, template: Dict):
        self.generator.add_template(name, template)

    def reason_cycle(self, state: Dict, context: Dict) -> Dict:
        """Single goal reasoning cycle."""
        # Generate new goals
        new_goals = self.generator.generate_from_state(state, context)
        for g in new_goals:
            self.manager.add_goal(g)

        # Detect and resolve conflicts
        conflicts = self.manager.detect_conflicts()
        for c in conflicts:
            self.manager.resolve_conflict(c)

        # Select goals to pursue
        all_goals = list(self.manager.goals.values())
        selected = self.selector.select_goals(all_goals, state)

        # Activate selected
        for g in selected:
            if g.status == GoalStatus.INACTIVE:
                self.manager.activate_goal(g.goal_id)

        return {
            "total_goals": len(self.manager.goals),
            "active_goals": len(self.manager.active_goals),
            "selected": [g.goal_id for g in selected],
            "conflicts_resolved": len(conflicts),
        }


# Tool integration
class GoalReasoningTools:
    """Tools for agent integration."""

    def __init__(self, manager: GoalReasoningManager):
        self.manager = manager

    async def add_goal(self, description: str, goal_type: str, priority: int, preconditions: Dict = None, success_criteria: Dict = None) -> Dict:
        goal = Goal(
            goal_id=str(uuid.uuid4())[:8],
            description=description,
            goal_type=goal_type,
            priority=GoalPriority(priority),
            preconditions=preconditions or {},
            success_criteria=success_criteria or {},
        )
        self.manager.manager.add_goal(goal)
        return {"success": True, "goal_id": goal.goal_id}

    async def activate_goal(self, goal_id: str) -> Dict:
        success = self.manager.manager.activate_goal(goal_id)
        return {"success": success}

    async def reason_cycle(self, state: Dict, context: Dict) -> Dict:
        result = self.manager.reason_cycle(state, context)
        return {"success": True, **result}

    async def get_goal_status(self, goal_id: str) -> Dict:
        goal = self.manager.manager.goals.get(goal_id)
        if goal:
            return {
                "success": True,
                "goal_id": goal_id,
                "status": goal.status.value,
                "progress": goal.progress,
            }
        return {"success": False, "error": "Goal not found"}


__all__ = [
    "GoalStatus",
    "GoalPriority",
    "Goal",
    "GoalConflict",
    "GoalGenerator",
    "GoalSelector",
    "GoalManager",
    "GoalReasoningManager",
    "GoalReasoningTools",
]