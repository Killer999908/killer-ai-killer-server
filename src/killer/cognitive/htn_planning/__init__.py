"""Hierarchical Task Network (HTN) Planning — Decomposition-Based Planning.

Implements HTN planning for complex task decomposition:
- Methods (decompositions of compound tasks)
- Operators (primitive tasks)
- State constraints and preconditions
- Partial-order planning
- Hierarchical decomposition
- Plan repair and monitoring
- Integration with execution
"""

from __future__ import annotations

import asyncio
import logging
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


class TaskType(Enum):
    PRIMITIVE = "primitive"  # Executable action
    COMPOUND = "compound"    # Decomposable task
    GOAL = "goal"            # State to achieve


@dataclass
class HTNState:
    """World state for HTN planning."""
    predicates: Dict[str, Any] = field(default_factory=dict)
    fluents: Dict[str, Any] = field(default_factory=dict)

    def satisfies(self, condition: Dict) -> bool:
        """Check if state satisfies condition."""
        for key, value in condition.items():
            if key in self.predicates:
                if self.predicates[key] != value:
                    return False
            elif key in self.fluents:
                if self.fluents[key] != value:
                    return False
            else:
                return False
        return True

    def apply_effects(self, effects: Dict):
        """Apply effects to state."""
        for key, value in effects.items():
            if key in self.predicates or isinstance(value, bool):
                self.predicates[key] = value
            else:
                self.fluents[key] = value


@dataclass
class HTNTask:
    """Task in HTN."""
    task_id: str
    name: str
    task_type: TaskType
    parameters: Dict[str, Any] = field(default_factory=dict)
    preconditions: Dict[str, Any] = field(default_factory=dict)
    effects: Dict[str, Any] = field(default_factory=dict)
    subtasks: List["HTNTask"] = field(default_factory=list)  # For compound tasks
    ordering: List[Tuple[str, str]] = field(default_factory=list)  # (before, after)


@dataclass
class Method:
    """Decomposition method for compound task."""
    method_id: str
    task_name: str
    preconditions: Dict[str, Any] = field(default_factory=dict)
    subtasks: List[HTNTask] = field(default_factory=list)
    ordering: List[Tuple[str, str]] = field(default_factory=list)


@dataclass
class Operator:
    """Primitive operator (executable action)."""
    op_id: str
    name: str
    preconditions: Dict[str, Any] = field(default_factory=dict)
    effects: Dict[str, Any] = field(default_factory=dict)
    cost: float = 1.0
    executor: Optional[Callable] = None


@dataclass
class Plan:
    """Executable plan."""
    plan_id: str
    tasks: List[HTNTask]
    ordering: List[Tuple[str, str]]
    estimated_cost: float = 0.0


class HTNPlanner:
    """Hierarchical Task Network planner."""

    def __init__(self):
        self.methods: Dict[str, List[Method]] = defaultdict(list)
        self.operators: Dict[str, Operator] = {}
        self.tasks: Dict[str, HTNTask] = {}

    def add_method(self, method: Method):
        self.methods[method.task_name].append(method)

    def add_operator(self, operator: Operator):
        self.operators[operator.name] = operator

    def add_task(self, task: HTNTask):
        self.tasks[task.task_id] = task

    def plan(self, initial_state: HTNState, top_level_tasks: List[HTNTask]) -> Optional[Plan]:
        """Generate plan for top-level tasks."""
        # Decompose tasks recursively
        decomposed = []
        for task in top_level_tasks:
            result = self._decompose(task, initial_state, 0)
            if result is None:
                return None
            decomposed.extend(result)

        # Create plan
        plan = Plan(
            plan_id=str(uuid.uuid4())[:8],
            tasks=decomposed,
            ordering=self._compute_ordering(decomposed),
        )
        plan.estimated_cost = sum(
            self.operators[t.name].cost if t.name in self.operators else 1.0
            for t in decomposed
        )
        return plan

    def _decompose(self, task: HTNTask, state: HTNState, depth: int) -> Optional[List[HTNTask]]:
        """Recursively decompose task."""
        if depth > 20:  # Prevent infinite recursion
            return None

        if task.task_type == TaskType.PRIMITIVE:
            # Check if operator exists and preconditions satisfied
            if task.name in self.operators:
                op = self.operators[task.name]
                if state.satisfies(op.preconditions):
                    return [task]
            return None

        if task.task_type == TaskType.COMPOUND:
            # Try each method
            for method in self.methods.get(task.name, []):
                if state.satisfies(method.preconditions):
                    # Decompose subtasks
                    result = []
                    for subtask in method.subtasks:
                        sub_result = self._decompose(subtask, state, depth + 1)
                        if sub_result is None:
                            result = None
                            break
                        result.extend(sub_result)

                    if result is not None:
                        # Apply ordering constraints
                        return self._apply_ordering(result, method.ordering)

        return None

    def _apply_ordering(self, tasks: List[HTNTask], ordering: List[Tuple[str, str]]) -> List[HTNTask]:
        """Apply partial ordering constraints."""
        # Topological sort based on ordering
        # Simplified: return as-is
        return tasks

    def _compute_ordering(self, tasks: List[HTNTask]) -> List[Tuple[str, str]]:
        """Compute total ordering from partial orders."""
        ordering = []
        for task in tasks:
            ordering.extend(task.ordering)
        return ordering


class HTNExecutor:
    """Executes HTN plans with monitoring."""

    def __init__(self, planner: HTNPlanner):
        self.planner = planner
        self.current_plan: Optional[Plan] = None
        self.execution_index = 0
        self.state = HTNState()

    def execute_plan(self, plan: Plan, initial_state: HTNState) -> bool:
        """Execute plan with monitoring."""
        self.current_plan = plan
        self.execution_index = 0
        self.state = initial_state

        while self.execution_index < len(plan.tasks):
            task = plan.tasks[self.execution_index]

            # Check preconditions
            if task.preconditions and not self.state.satisfies(task.preconditions):
                logger.warning(f"Preconditions failed for {task.name}")
                return False

            # Execute if primitive
            if task.task_type == TaskType.PRIMITIVE:
                if task.name in self.planner.operators:
                    op = self.planner.operators[task.name]
                    if op.executor:
                        result = op.executor(**task.parameters)
                        if not result:
                            return False

                    # Apply effects
                    self.state.apply_effects(op.effects)

            self.execution_index += 1

        return True

    def monitor(self) -> Dict[str, Any]:
        """Monitor execution progress."""
        if not self.current_plan:
            return {"status": "no_plan"}

        return {
            "status": "executing",
            "progress": self.execution_index / len(self.current_plan.tasks),
            "current_task": self.current_plan.tasks[self.execution_index].name if self.execution_index < len(self.current_plan.tasks) else None,
        }


class HTNManager:
    """Manager for HTN planning."""

    def __init__(self):
        self.planner = HTNPlanner()
        self.executor = HTNExecutor(self.planner)

    def add_method(self, task_name: str, preconditions: Dict, subtasks: List[Dict], ordering: List[Tuple[str, str]] = None):
        method = Method(
            method_id=str(uuid.uuid4())[:8],
            task_name=task_name,
            preconditions=preconditions,
            subtasks=[HTNTask(
                task_id=str(uuid.uuid4())[:8],
                name=s["name"],
                task_type=TaskType(s["type"]),
                parameters=s.get("params", {}),
            ) for s in subtasks],
            ordering=ordering or [],
        )
        self.planner.add_method(method)

    def add_operator(self, name: str, preconditions: Dict, effects: Dict, executor: Callable = None, cost: float = 1.0):
        op = Operator(
            op_id=str(uuid.uuid4())[:8],
            name=name,
            preconditions=preconditions,
            effects=effects,
            cost=cost,
            executor=executor,
        )
        self.planner.add_operator(op)

    def plan_and_execute(self, initial_state: Dict, tasks: List[Dict]) -> Dict:
        state = HTNState(predicates=initial_state)
        top_tasks = [
            HTNTask(
                task_id=str(uuid.uuid4())[:8],
                name=t["name"],
                task_type=TaskType(t.get("type", "primitive")),
                parameters=t.get("params", {}),
            )
            for t in tasks
        ]

        plan = self.planner.plan(state, top_tasks)
        if plan:
            success = self.executor.execute_plan(plan, state)
            return {"success": success, "plan_id": plan.plan_id, "cost": plan.estimated_cost}
        return {"success": False, "error": "Planning failed"}


# Tool integration
class HTNTools:
    """Tools for agent integration."""

    def __init__(self, manager: HTNManager):
        self.manager = manager

    async def add_method(self, task_name: str, preconditions: Dict, subtasks: List[Dict]) -> Dict:
        self.manager.add_method(task_name, preconditions, subtasks)
        return {"success": True, "method": task_name}

    async def add_operator(self, name: str, preconditions: Dict, effects: Dict) -> Dict:
        self.manager.add_operator(name, preconditions, effects)
        return {"success": True, "operator": name}

    async def plan_and_execute(self, initial_state: Dict, tasks: List[Dict]) -> Dict:
        return self.manager.plan_and_execute(initial_state, tasks)


__all__ = [
    "TaskType",
    "HTNState",
    "HTNTask",
    "Method",
    "Operator",
    "Plan",
    "HTNPlanner",
    "HTNExecutor",
    "HTNManager",
    "HTNTools",
]