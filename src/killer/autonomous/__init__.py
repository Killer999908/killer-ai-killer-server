"""Autonomous Agent Framework — Goal-Driven, Self-Planning, Continuous Learning.

Provides fully autonomous agents that:
- Accept high-level goals and decompose them
- Plan multi-step strategies with branching
- Execute with tool use and error recovery
- Monitor progress and self-correct
- Learn from outcomes and update strategies
- Coordinate with other agents
- Persist state for long-running tasks
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
import uuid
from abc import ABC, abstractmethod
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Set, Tuple, Union

try:
    import networkx as nx
    HAS_NETWORKX = True
except ImportError:
    HAS_NETWORKX = False

logger = logging.getLogger(__name__)


class GoalStatus(Enum):
    PENDING = "pending"
    PLANNING = "planning"
    EXECUTING = "executing"
    WAITING = "waiting"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class StepStatus(Enum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    SKIPPED = "skipped"
    RETRYING = "retrying"


class AgentCapability(Enum):
    REASONING = "reasoning"
    PLANNING = "planning"
    TOOL_USE = "tool_use"
    CODE_EXECUTION = "code_execution"
    WEB_SEARCH = "web_search"
    FILE_OPS = "file_ops"
    VISION = "vision"
    COMPUTER_USE = "computer_use"
    MEMORY = "memory"
    COMMUNICATION = "communication"
    LEARNING = "learning"


@dataclass
class Goal:
    """High-level goal for an autonomous agent."""
    id: str
    description: str
    success_criteria: List[str]
    priority: int = 1
    deadline: Optional[float] = None
    context: Dict[str, Any] = field(default_factory=dict)
    status: GoalStatus = GoalStatus.PENDING
    created_at: datetime = field(default_factory=datetime.now)
    updated_at: datetime = field(default_factory=datetime.now)
    completed_at: Optional[datetime] = None
    parent_goal_id: Optional[str] = None
    sub_goals: List[str] = field(default_factory=list)


@dataclass
class PlanStep:
    """Single step in an execution plan."""
    id: str
    goal_id: str
    description: str
    action: str  # tool name or "reasoning"
    parameters: Dict[str, Any] = field(default_factory=dict)
    expected_output: str = ""
    dependencies: List[str] = field(default_factory=list)  # step IDs
    status: StepStatus = StepStatus.PENDING
    result: Any = None
    error: Optional[str] = None
    retry_count: int = 0
    max_retries: int = 3
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None
    duration_ms: float = 0


@dataclass
class ExecutionContext:
    """Context for plan execution."""
    goal: Goal
    plan: List[PlanStep]
    variables: Dict[str, Any] = field(default_factory=dict)
    artifacts: Dict[str, Any] = field(default_factory=dict)
    step_results: Dict[str, Any] = field(default_factory=dict)
    current_step: Optional[str] = None
    execution_log: List[Dict] = field(default_factory=list)


class Planner(ABC):
    """Abstract planner for goal decomposition."""

    @abstractmethod
    async def create_plan(self, goal: Goal, context: Dict = None) -> List[PlanStep]:
        pass

    @abstractmethod
    async def replan(self, context: ExecutionContext, failed_step: PlanStep) -> List[PlanStep]:
        pass


class LLMPlanner(Planner):
    """LLM-based planner."""

    def __init__(self, engine, model: str):
        self.engine = engine
        self.model = model

    async def create_plan(self, goal: Goal, context: Dict = None) -> List[PlanStep]:
        prompt = f"""Create a detailed execution plan for this goal.

Goal: {goal.description}
Success Criteria: {', '.join(goal.success_criteria)}
Context: {json.dumps(context or {}, indent=2)}

Break down into atomic steps. Each step should have:
- description: what to do
- action: tool name or "reasoning"
- parameters: input for the action
- expected_output: what success looks like
- dependencies: other step IDs this depends on

Return JSON array of steps. Use step IDs like "step_1", "step_2"."""

        # This would call the LLM
        # For now, return a basic plan structure
        return [
            PlanStep(
                id="step_1",
                goal_id=goal.id,
                description="Analyze goal and gather information",
                action="reasoning",
                parameters={"task": "Understand the goal and identify required information"},
                expected_output="Clear understanding of what needs to be done",
            ),
            PlanStep(
                id="step_2",
                goal_id=goal.id,
                description="Execute main task",
                action="tool_use",
                parameters={"tool": "auto", "task": goal.description},
                expected_output="Task completed with results",
                dependencies=["step_1"],
            ),
            PlanStep(
                id="step_3",
                goal_id=goal.id,
                description="Verify success criteria",
                action="reasoning",
                parameters={"criteria": goal.success_criteria},
                expected_output="All success criteria met",
                dependencies=["step_2"],
            ),
        ]

    async def replan(self, context: ExecutionContext, failed_step: PlanStep) -> List[PlanStep]:
        prompt = f"""The previous plan failed. Create a recovery plan.

Failed Step: {failed_step.description}
Error: {failed_step.error}
Completed Steps: {[s.description for s in context.plan if s.status == StepStatus.COMPLETED]}
Remaining Steps: {[s.description for s in context.plan if s.status == StepStatus.PENDING]}

Create a new plan to recover and complete the goal."""

        # Return recovery steps
        return [
            PlanStep(
                id=f"recovery_{uuid.uuid4().hex[:8]}",
                goal_id=context.goal.id,
                description=f"Recover from: {failed_step.error}",
                action="reasoning",
                parameters={"error": failed_step.error, "context": context.variables},
                expected_output="Recovery strategy identified",
            ),
            PlanStep(
                id=f"retry_{failed_step.id}",
                goal_id=context.goal.id,
                description=f"Retry: {failed_step.description}",
                action=failed_step.action,
                parameters=failed_step.parameters,
                expected_output=failed_step.expected_output,
                dependencies=[],
            ),
        ]


class Executor:
    """Executes plan steps with tool integration."""

    def __init__(self, tool_registry: Dict[str, Callable] = None):
        self.tools = tool_registry or {}

    def register_tool(self, name: str, func: Callable):
        self.tools[name] = func

    async def execute_step(self, step: PlanStep, context: ExecutionContext) -> Any:
        """Execute a single plan step."""
        step.status = StepStatus.RUNNING
        step.started_at = datetime.now()

        try:
            if step.action == "reasoning":
                result = await self._execute_reasoning(step, context)
            elif step.action == "tool_use":
                result = await self._execute_tool(step, context)
            elif step.action in self.tools:
                result = await self._execute_custom_tool(step, context)
            else:
                raise ValueError(f"Unknown action: {step.action}")

            step.result = result
            step.status = StepStatus.COMPLETED
            step.completed_at = datetime.now()
            step.duration_ms = (step.completed_at - step.started_at).total_seconds() * 1000

            # Store in context
            context.step_results[step.id] = result
            context.artifacts[step.id] = result

            return result

        except Exception as e:
            step.error = str(e)
            step.status = StepStatus.FAILED
            step.completed_at = datetime.now()
            step.duration_ms = (step.completed_at - step.started_at).total_seconds() * 1000
            raise

    async def _execute_reasoning(self, step: PlanStep, context: ExecutionContext) -> Any:
        """Execute reasoning step (would call LLM)."""
        # This is where you'd integrate with your reasoning engine
        return {"analysis": f"Reasoned about: {step.parameters.get('task', step.description)}"}

    async def _execute_tool(self, step: PlanStep, context: ExecutionContext) -> Any:
        """Execute a tool call."""
        tool_name = step.parameters.get("tool")
        if tool_name and tool_name in self.tools:
            func = self.tools[tool_name]
            args = step.parameters.get("args", {})
            if asyncio.iscoroutinefunction(func):
                return await func(**args)
            return func(**args)
        return {"error": f"Tool {tool_name} not found"}

    async def _execute_custom_tool(self, step: PlanStep, context: ExecutionContext) -> Any:
        """Execute a custom registered tool."""
        func = self.tools[step.action]
        args = step.parameters
        if asyncio.iscoroutinefunction(func):
            return await func(**args)
        return func(**args)


class Monitor:
    """Monitors execution and triggers recovery."""

    def __init__(
        self,
        max_step_retries: int = 3,
        max_total_retries: int = 10,
        timeout_per_step: float = 300.0,
    ):
        self.max_step_retries = max_step_retries
        self.max_total_retries = max_total_retries
        self.timeout_per_step = timeout_per_step
        self.total_retries = 0

    def check_step(self, step: PlanStep) -> Tuple[bool, Optional[str]]:
        """Check if step needs intervention. Returns (should_continue, reason)."""
        if step.status == StepStatus.FAILED:
            if step.retry_count < self.max_step_retries:
                return True, f"Retry {step.retry_count + 1}/{self.max_step_retries}"
            elif self.total_retries < self.max_total_retries:
                self.total_retries += 1
                return True, f"Global retry {self.total_retries}/{self.max_total_retries}"
            return False, "Max retries exceeded"

        if step.started_at and (datetime.now() - step.started_at).total_seconds() > self.timeout_per_step:
            return False, "Step timeout"

        return True, None

    def should_continue_goal(self, goal: Goal, context: ExecutionContext) -> Tuple[bool, Optional[str]]:
        """Check if goal should continue."""
        if goal.deadline and time.time() > goal.deadline:
            return False, "Goal deadline exceeded"

        failed_steps = [s for s in context.plan if s.status == StepStatus.FAILED and s.retry_count >= self.max_step_retries]
        if failed_steps:
            return False, f"Unrecoverable failures: {[s.id for s in failed_steps]}"

        return True, None


class AutonomousAgent:
    """Fully autonomous goal-driven agent."""

    def __init__(
        self,
        planner: Planner,
        executor: Executor,
        monitor: Monitor = None,
        capabilities: List[AgentCapability] = None,
        memory_manager = None,
    ):
        self.planner = planner
        self.executor = executor
        self.monitor = monitor or Monitor()
        self.capabilities = capabilities or [AgentCapability.REASONING, AgentCapability.PLANNING, AgentCapability.TOOL_USE]
        self.memory = memory_manager
        self.active_goals: Dict[str, Goal] = {}
        self.execution_contexts: Dict[str, ExecutionContext] = {}

    async def pursue_goal(self, goal: Goal) -> Dict[str, Any]:
        """Pursue a goal autonomously."""
        goal.status = GoalStatus.PLANNING
        self.active_goals[goal.id] = goal

        # Create initial plan
        plan = await self.planner.create_plan(goal, goal.context)
        context = ExecutionContext(goal=goal, plan=plan)
        self.execution_contexts[goal.id] = context

        goal.status = GoalStatus.EXECUTING

        # Execute plan
        while True:
            # Check if goal should continue
            should_continue, reason = self.monitor.should_continue_goal(goal, context)
            if not should_continue:
                goal.status = GoalStatus.FAILED
                return self._finalize_goal(goal, context, reason)

            # Find next executable step
            next_step = self._get_next_step(context)
            if not next_step:
                # All steps done
                if self._verify_success(goal, context):
                    goal.status = GoalStatus.COMPLETED
                    goal.completed_at = datetime.now()
                    return self._finalize_goal(goal, context, "All steps completed successfully")
                else:
                    goal.status = GoalStatus.FAILED
                    return self._finalize_goal(goal, context, "Success criteria not met")

            # Execute step
            try:
                goal.status = GoalStatus.EXECUTING
                result = await self.executor.execute_step(next_step, context)

                # Log execution
                context.execution_log.append({
                    "step_id": next_step.id,
                    "action": next_step.action,
                    "status": next_step.status.value,
                    "result": str(result)[:500],
                    "timestamp": datetime.now().isoformat(),
                })

            except Exception as e:
                # Handle failure
                should_retry, retry_reason = self.monitor.check_step(next_step)
                if should_retry:
                    next_step.status = StepStatus.RETRYING
                    next_step.retry_count += 1
                    context.execution_log.append({
                        "step_id": next_step.id,
                        "action": next_step.action,
                        "status": "retrying",
                        "error": str(e),
                        "retry_count": next_step.retry_count,
                        "timestamp": datetime.now().isoformat(),
                    })
                    continue
                else:
                    # Replan
                    goal.status = GoalStatus.PLANNING
                    new_plan = await self.planner.replan(context, next_step)
                    context.plan = [s for s in context.plan if s.status == StepStatus.COMPLETED] + new_plan
                    continue

        return self._finalize_goal(goal, context)

    def _get_next_step(self, context: ExecutionContext) -> Optional[PlanStep]:
        """Get next executable step (dependencies satisfied)."""
        for step in context.plan:
            if step.status != StepStatus.PENDING:
                continue
            # Check dependencies
            deps_satisfied = all(
                context.step_results.get(dep_id) is not None
                for dep_id in step.dependencies
            )
            if deps_satisfied:
                return step
        return None

    def _verify_success(self, goal: Goal, context: ExecutionContext) -> bool:
        """Verify all success criteria are met."""
        for criterion in goal.success_criteria:
            # Simple check - in reality would use LLM to evaluate
            if criterion.lower() not in str(context.step_results).lower():
                return False
        return True

    def _finalize_goal(self, goal: Goal, context: ExecutionContext, message: str = "") -> Dict[str, Any]:
        goal.updated_at = datetime.now()
        return {
            "goal_id": goal.id,
            "status": goal.status.value,
            "message": message,
            "completed_steps": len([s for s in context.plan if s.status == StepStatus.COMPLETED]),
            "failed_steps": len([s for s in context.plan if s.status == StepStatus.FAILED]),
            "execution_log": context.execution_log,
            "artifacts": context.artifacts,
        }

    async def pursue_goals(self, goals: List[Goal], parallel: bool = False) -> List[Dict[str, Any]]:
        """Pursue multiple goals."""
        if parallel:
            tasks = [self.pursue_goal(g) for g in goals]
            return await asyncio.gather(*tasks)
        else:
            results = []
            for goal in goals:
                result = await self.pursue_goal(goal)
                results.append(result)
            return results


class AgentSwarm:
    """Coordinate multiple autonomous agents."""

    def __init__(self):
        self.agents: Dict[str, AutonomousAgent] = {}
        self.shared_memory = {}
        self.message_bus: asyncio.Queue = asyncio.Queue()

    def add_agent(self, agent_id: str, agent: AutonomousAgent):
        self.agents[agent_id] = agent

    async def delegate(self, from_agent: str, to_agent: str, goal: Goal) -> Dict[str, Any]:
        """Delegate a goal to another agent."""
        if to_agent not in self.agents:
            raise ValueError(f"Agent {to_agent} not found")
        goal.context["delegated_from"] = from_agent
        return await self.agents[to_agent].pursue_goal(goal)

    async def broadcast(self, sender: str, message: Dict[str, Any]):
        """Broadcast message to all agents."""
        await self.message_bus.put({"sender": sender, "message": message, "timestamp": datetime.now()})

    async def collaborate(self, goal: Goal, agent_ids: List[str]) -> List[Dict[str, Any]]:
        """Have multiple agents collaborate on a goal."""
        # Split goal into sub-goals for each agent
        sub_goals = await self._decompose_for_collaboration(goal, agent_ids)

        tasks = []
        for agent_id, sub_goal in zip(agent_ids, sub_goals):
            if agent_id in self.agents:
                tasks.append(self.agents[agent_id].pursue_goal(sub_goal))

        return await asyncio.gather(*tasks)

    async def _decompose_for_collaboration(self, goal: Goal, agent_ids: List[str]) -> List[Goal]:
        """Decompose goal for collaborative execution."""
        # Simple round-robin for now
        sub_goals = []
        for i, agent_id in enumerate(agent_ids):
            sub_goals.append(Goal(
                id=f"{goal.id}_sub_{i}",
                description=f"{goal.description} (part {i+1}/{len(agent_ids)})",
                success_criteria=goal.success_criteria,
                parent_goal_id=goal.id,
                context={**goal.context, "agent_id": agent_id},
            ))
        return sub_goals


# Tool integration
class AutonomousAgentTools:
    """Tools for agent integration."""

    def __init__(self, agent: AutonomousAgent):
        self.agent = agent

    async def create_goal(self, description: str, success_criteria: List[str], priority: int = 1) -> Dict[str, Any]:
        """Create and pursue a new goal."""
        goal = Goal(
            id=str(uuid.uuid4())[:8],
            description=description,
            success_criteria=success_criteria,
            priority=priority,
        )
        result = await self.agent.pursue_goal(goal)
        return {"success": True, "goal_id": goal.id, "result": result}

    async def get_goal_status(self, goal_id: str) -> Dict[str, Any]:
        """Get status of a goal."""
        if goal_id in self.agent.active_goals:
            goal = self.agent.active_goals[goal_id]
            context = self.agent.execution_contexts.get(goal_id)
            return {
                "success": True,
                "goal_id": goal_id,
                "status": goal.status.value,
                "progress": len([s for s in context.plan if s.status == StepStatus.COMPLETED]) / len(context.plan) if context else 0,
            }
        return {"success": False, "error": "Goal not found"}

    async def cancel_goal(self, goal_id: str) -> Dict[str, Any]:
        """Cancel a goal."""
        if goal_id in self.agent.active_goals:
            goal = self.agent.active_goals[goal_id]
            goal.status = GoalStatus.CANCELLED
            return {"success": True, "message": "Goal cancelled"}
        return {"success": False, "error": "Goal not found"}


__all__ = [
    "GoalStatus",
    "StepStatus",
    "AgentCapability",
    "Goal",
    "PlanStep",
    "ExecutionContext",
    "Planner",
    "LLMPlanner",
    "Executor",
    "Monitor",
    "AutonomousAgent",
    "AgentSwarm",
    "AutonomousAgentTools",
]