"""Advanced Reasoning Engine — Chain of Thought, Tree of Thoughts, Self-Reflection.

This module provides sophisticated reasoning capabilities that can be composed
into any agent. It implements:
- Chain of Thought (CoT) with explicit intermediate steps
- Tree of Thoughts (ToT) with branching search and evaluation
- Self-Reflection / Self-Correction loops
- Meta-reasoning for strategy selection
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, List, Optional, Tuple

from killer.core.events import EventBus
from killer.core.types import Message, Role
from killer.engine._base import InferenceEngine

logger = logging.getLogger(__name__)


class ReasoningStrategy(Enum):
    COT = "chain_of_thought"
    TOT = "tree_of_thoughts"
    REFLECTION = "self_reflection"
    REACT = "react"
    PLAN_AND_SOLVE = "plan_and_solve"


@dataclass
class ThoughtNode:
    """A node in the Tree of Thoughts."""
    state: str
    thought: str
    depth: int
    parent: Optional["ThoughtNode"] = None
    children: List["ThoughtNode"] = field(default_factory=list)
    score: float = 0.0
    visits: int = 0
    is_terminal: bool = False
    action: Optional[str] = None

    def ucb1(self, exploration: float = 1.414) -> float:
        """Upper Confidence Bound for tree search."""
        if self.visits == 0:
            return float('inf')
        import math
        return self.score / self.visits + exploration * math.sqrt(math.log(self.parent.visits) / self.visits) if self.parent else 0


@dataclass
class ReasoningTrace:
    """Complete trace of a reasoning process."""
    strategy: ReasoningStrategy
    question: str
    steps: List[dict]
    final_answer: str
    confidence: float
    metadata: dict = field(default_factory=dict)


class ChainOfThought:
    """Chain of Thought reasoning with explicit step decomposition."""

    COT_PROMPT = """You are an expert reasoner. Solve the problem by thinking step by step.

For each step:
1. State what you're doing (THOUGHT)
2. Show your work (REASONING)
3. State the intermediate conclusion (CONCLUSION)

Format:
THOUGHT: <what you're analyzing>
REASONING: <detailed reasoning>
CONCLUSION: <intermediate result>

Repeat until you reach the final answer.
FINAL ANSWER: <your final answer>"""

    def __init__(
        self,
        engine: InferenceEngine,
        model: str,
        max_steps: int = 10,
        temperature: float = 0.3,
        max_tokens: int = 2048,
    ):
        self.engine = engine
        self.model = model
        self.max_steps = max_steps
        self.temperature = temperature
        self.max_tokens = max_tokens

    async def reason(
        self,
        question: str,
        context: str = "",
        on_step: Optional[Callable[[dict], None]] = None,
    ) -> ReasoningTrace:
        messages = [
            Message(role=Role.SYSTEM, content=self.COT_PROMPT),
            Message(role=Role.USER, content=f"Context:\n{context}\n\nQuestion: {question}" if context else f"Question: {question}"),
        ]

        steps = []
        for step_num in range(self.max_steps):
            result = await self.engine.generate(
                messages,
                model=self.model,
                temperature=self.temperature,
                max_tokens=self.max_tokens,
            )
            content = result.get("content", "")

            # Parse step
            thought_match = re.search(r"THOUGHT:\s*(.*?)(?=REASONING:|CONCLUSION:|FINAL ANSWER:|$)", content, re.DOTALL | re.IGNORECASE)
            reasoning_match = re.search(r"REASONING:\s*(.*?)(?=CONCLUSION:|FINAL ANSWER:|$)", content, re.DOTALL | re.IGNORECASE)
            conclusion_match = re.search(r"CONCLUSION:\s*(.*?)(?=THOUGHT:|FINAL ANSWER:|$)", content, re.DOTALL | re.IGNORECASE)
            final_match = re.search(r"FINAL ANSWER:\s*(.*)", content, re.DOTALL | re.IGNORECASE)

            step = {
                "step": step_num + 1,
                "thought": thought_match.group(1).strip() if thought_match else "",
                "reasoning": reasoning_match.group(1).strip() if reasoning_match else "",
                "conclusion": conclusion_match.group(1).strip() if conclusion_match else "",
            }
            steps.append(step)

            if on_step:
                on_step(step)

            if final_match:
                final_answer = final_match.group(1).strip()
                return ReasoningTrace(
                    strategy=ReasoningStrategy.COT,
                    question=question,
                    steps=steps,
                    final_answer=final_answer,
                    confidence=0.9,
                    metadata={"steps_taken": len(steps)},
                )

            # Continue with the conclusion as context
            messages.append(Message(role=Role.ASSISTANT, content=content))

        # Max steps reached
        return ReasoningTrace(
            strategy=ReasoningStrategy.COT,
            question=question,
            steps=steps,
            final_answer="Max reasoning steps reached without final answer.",
            confidence=0.3,
            metadata={"steps_taken": len(steps), "maxed_out": True},
        )


class TreeOfThoughts:
    """Tree of Thoughts with MCTS-style search."""

    EVALUATE_PROMPT = """Evaluate this reasoning state on a scale of 0-10:

State: {state}
Thought: {thought}

Criteria:
- Progress toward solution (0-10)
- Logical correctness (0-10)
- Completeness (0-10)

Return JSON: {{"score": <0-10>, "reasoning": "<brief>"}}"""

    GENERATE_THOUGHTS_PROMPT = """Given the current state, generate {num_thoughts} distinct next thoughts.

Current State: {state}

Generate diverse approaches. Each thought should be a concrete reasoning step.
Return JSON array: ["thought1", "thought2", ...]"""

    def __init__(
        self,
        engine: InferenceEngine,
        model: str,
        branching_factor: int = 3,
        max_depth: int = 5,
        num_simulations: int = 20,
        temperature: float = 0.7,
        max_tokens: int = 1024,
    ):
        self.engine = engine
        self.model = model
        self.branching_factor = branching_factor
        self.max_depth = max_depth
        self.num_simulations = num_simulations
        self.temperature = temperature
        self.max_tokens = max_tokens

    async def reason(
        self,
        question: str,
        context: str = "",
        on_node_expanded: Optional[Callable[[ThoughtNode], None]] = None,
    ) -> ReasoningTrace:
        root = ThoughtNode(state=question, thought="Initial problem", depth=0)

        for _ in range(self.num_simulations):
            node = self._select(root)
            if node.depth < self.max_depth and not node.is_terminal:
                await self._expand(node, context)
                if on_node_expanded:
                    for child in node.children:
                        on_node_expanded(child)
            await self._simulate(node, context)
            self._backpropagate(node)

        # Extract best path
        best_path = self._get_best_path(root)
        final_answer = best_path[-1].thought if best_path else "No solution found"

        steps = [
            {"depth": n.depth, "thought": n.thought, "score": n.score / max(n.visits, 1)}
            for n in best_path
        ]

        return ReasoningTrace(
            strategy=ReasoningStrategy.TOT,
            question=question,
            steps=steps,
            final_answer=final_answer,
            confidence=min(best_path[-1].score / max(best_path[-1].visits, 1) / 10.0, 1.0) if best_path else 0.0,
            metadata={"simulations": self.num_simulations, "branching": self.branching_factor},
        )

    def _select(self, node: ThoughtNode) -> ThoughtNode:
        """Select node using UCB1."""
        while node.children and not node.is_terminal:
            node = max(node.children, key=lambda c: c.ucb1())
        return node

    async def _expand(self, node: ThoughtNode, context: str):
        """Generate child thoughts."""
        prompt = self.GENERATE_THOUGHTS_PROMPT.format(
            num_thoughts=self.branching_factor,
            state=node.state,
        )
        messages = [
            Message(role=Role.SYSTEM, content="You generate diverse reasoning steps."),
            Message(role=Role.USER, content=prompt),
        ]
        result = await self.engine.generate(messages, model=self.model, temperature=self.temperature, max_tokens=self.max_tokens)
        try:
            thoughts = json.loads(result.get("content", "[]"))
            for thought in thoughts[:self.branching_factor]:
                child = ThoughtNode(
                    state=f"{node.state}\n→ {thought}",
                    thought=thought,
                    depth=node.depth + 1,
                    parent=node,
                )
                node.children.append(child)
        except json.JSONDecodeError:
            pass

    async def _simulate(self, node: ThoughtNode, context: str):
        """Evaluate a node."""
        prompt = self.EVALUATE_PROMPT.format(state=node.state, thought=node.thought)
        messages = [
            Message(role=Role.SYSTEM, content="You evaluate reasoning quality."),
            Message(role=Role.USER, content=prompt),
        ]
        result = await self.engine.generate(messages, model=self.model, temperature=0.1, max_tokens=512)
        try:
            eval_data = json.loads(result.get("content", "{}"))
            score = float(eval_data.get("score", 0))
            node.score += score
            node.visits += 1
            if score >= 9.0:
                node.is_terminal = True
        except (json.JSONDecodeError, ValueError):
            node.visits += 1

    def _backpropagate(self, node: ThoughtNode):
        """Propagate score up the tree."""
        while node.parent:
            node.parent.visits += 1
            node = node.parent

    def _get_best_path(self, root: ThoughtNode) -> List[ThoughtNode]:
        """Extract highest-scoring path."""
        path = [root]
        node = root
        while node.children:
            node = max(node.children, key=lambda c: c.score / max(c.visits, 1))
            path.append(node)
        return path


class SelfReflection:
    """Self-Reflection / Self-Correction loops."""

    REFLECTION_PROMPT = """You are a careful reviewer. Analyze the previous answer for errors, gaps, or improvements.

Original Question: {question}
Previous Answer: {answer}

Identify:
1. Factual errors or hallucinations
2. Logical gaps or leaps
3. Missing considerations
4. Better approaches

If the answer is correct and complete, respond: "CORRECT - No issues found."
Otherwise, provide specific critiques and a CORRECTED ANSWER."""

    IMPROVE_PROMPT = """Based on the critique, provide an improved answer.

Original Question: {question}
Previous Answer: {answer}
Critique: {critique}

Provide a complete, corrected answer. If the critique says CORRECT, just restate the answer."""

    def __init__(
        self,
        engine: InferenceEngine,
        model: str,
        max_iterations: int = 3,
        temperature: float = 0.3,
        max_tokens: int = 2048,
    ):
        self.engine = engine
        self.model = model
        self.max_iterations = max_iterations
        self.temperature = temperature
        self.max_tokens = max_tokens

    async def reason(
        self,
        question: str,
        initial_answer: str,
        context: str = "",
        on_iteration: Optional[Callable[[dict], None]] = None,
    ) -> ReasoningTrace:
        current_answer = initial_answer
        steps = []

        for iteration in range(self.max_iterations):
            # Reflect
            messages = [
                Message(role=Role.SYSTEM, content=self.REFLECTION_PROMPT),
                Message(role=Role.USER, content=f"Context:\n{context}\n\nQuestion: {question}\n\nAnswer: {current_answer}" if context else f"Question: {question}\n\nAnswer: {current_answer}"),
            ]
            result = await self.engine.generate(messages, model=self.model, temperature=self.temperature, max_tokens=self.max_tokens)
            critique = result.get("content", "").strip()

            step = {
                "iteration": iteration + 1,
                "critique": critique,
                "answer_before": current_answer,
            }

            if "CORRECT - No issues found" in critique:
                step["action"] = "accepted"
                steps.append(step)
                if on_iteration:
                    on_iteration(step)
                break

            # Improve
            messages = [
                Message(role=Role.SYSTEM, content=self.IMPROVE_PROMPT),
                Message(role=Role.USER, content=f"Question: {question}\n\nAnswer: {current_answer}\n\nCritique: {critique}"),
            ]
            result = await self.engine.generate(messages, model=self.model, temperature=self.temperature, max_tokens=self.max_tokens)
            improved = result.get("content", "").strip()

            step["answer_after"] = improved
            step["action"] = "improved"
            steps.append(step)

            if on_iteration:
                on_iteration(step)

            current_answer = improved

        return ReasoningTrace(
            strategy=ReasoningStrategy.REFLECTION,
            question=question,
            steps=steps,
            final_answer=current_answer,
            confidence=0.9 if len(steps) < self.max_iterations else 0.7,
            metadata={"iterations": len(steps)},
        )


class PlanAndSolve:
    """Plan-and-Solve: explicit planning phase then execution."""

    PLAN_PROMPT = """Create a detailed step-by-step plan to solve this problem.

Question: {question}

Return JSON:
{{
  "plan": [
    {{"step": 1, "action": "description", "tool": "tool_name_or_null", "expected_output": "what this produces"}},
    ...
  ],
  "reasoning": "why this plan works"
}}"""

    SOLVE_PROMPT = """Execute this plan step by step.

Question: {question}
Plan: {plan}
Context: {context}

For each step, provide:
THOUGHT: what you're doing
ACTION: tool call or reasoning
OBSERVATION: result
CONCLUSION: what you learned

When all steps done:
FINAL ANSWER: complete answer"""

    def __init__(
        self,
        engine: InferenceEngine,
        model: str,
        temperature: float = 0.3,
        max_tokens: int = 2048,
    ):
        self.engine = engine
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens

    async def reason(
        self,
        question: str,
        context: str = "",
        available_tools: List[str] = None,
        on_step: Optional[Callable[[dict], None]] = None,
    ) -> ReasoningTrace:
        # Planning phase
        tools_desc = f"Available tools: {', '.join(available_tools)}" if available_tools else "No external tools"
        messages = [
            Message(role=Role.SYSTEM, content=self.PLAN_PROMPT),
            Message(role=Role.USER, content=f"{tools_desc}\n\nQuestion: {question}"),
        ]
        result = await self.engine.generate(messages, model=self.model, temperature=0.2, max_tokens=self.max_tokens)
        try:
            plan_data = json.loads(result.get("content", "{}"))
            plan = plan_data.get("plan", [])
        except json.JSONDecodeError:
            plan = []

        steps = [{"phase": "plan", "plan": plan}]

        # Execution phase
        execution_context = context
        for step_data in plan:
            step_num = step_data.get("step", 0)
            action = step_data.get("action", "")
            tool = step_data.get("tool")

            solve_messages = [
                Message(role=Role.SYSTEM, content=self.SOLVE_PROMPT),
                Message(role=Role.USER, content=f"Question: {question}\nPlan: {json.dumps(plan)}\nContext: {execution_context}\n\nExecuting Step {step_num}: {action}"),
            ]
            result = await self.engine.generate(solve_messages, model=self.model, temperature=self.temperature, max_tokens=self.max_tokens)
            content = result.get("content", "")

            step_result = {
                "phase": "execute",
                "step": step_num,
                "action": action,
                "tool": tool,
                "output": content,
            }
            steps.append(step_result)

            if on_step:
                on_step(step_result)

            execution_context += f"\nStep {step_num} ({action}): {content}"

        # Final synthesis
        final_messages = [
            Message(role=Role.SYSTEM, content="Synthesize all steps into a final answer."),
            Message(role=Role.USER, content=f"Question: {question}\nAll steps:\n{json.dumps(steps, indent=2)}\n\nProvide FINAL ANSWER:"),
        ]
        result = await self.engine.generate(final_messages, model=self.model, temperature=0.2, max_tokens=self.max_tokens)
        final_answer = result.get("content", "").strip()

        return ReasoningTrace(
            strategy=ReasoningStrategy.PLAN_AND_SOLVE,
            question=question,
            steps=steps,
            final_answer=final_answer,
            confidence=0.85,
            metadata={"plan_steps": len(plan)},
        )


class AdvancedReasoner:
    """Unified interface for all reasoning strategies."""

    def __init__(
        self,
        engine: InferenceEngine,
        model: str,
        default_strategy: ReasoningStrategy = ReasoningStrategy.COT,
        **strategy_kwargs,
    ):
        self.engine = engine
        self.model = model
        self.default_strategy = default_strategy

        self.cot = ChainOfThought(engine, model, **strategy_kwargs.get("cot", {}))
        self.tot = TreeOfThoughts(engine, model, **strategy_kwargs.get("tot", {}))
        self.reflection = SelfReflection(engine, model, **strategy_kwargs.get("reflection", {}))
        self.plan_solve = PlanAndSolve(engine, model, **strategy_kwargs.get("plan_solve", {}))

    async def reason(
        self,
        question: str,
        strategy: Optional[ReasoningStrategy] = None,
        context: str = "",
        initial_answer: str = None,
        available_tools: List[str] = None,
        callbacks: Optional[dict] = None,
    ) -> ReasoningTrace:
        strategy = strategy or self.default_strategy
        callbacks = callbacks or {}

        if strategy == ReasoningStrategy.COT:
            return await self.cot.reason(question, context, callbacks.get("on_step"))
        elif strategy == ReasoningStrategy.TOT:
            return await self.tot.reason(question, context, callbacks.get("on_node_expanded"))
        elif strategy == ReasoningStrategy.REFLECTION:
            if not initial_answer:
                # Generate initial answer first
                messages = [Message(role=Role.USER, content=question)]
                result = await self.engine.generate(messages, model=self.model)
                initial_answer = result.get("content", "")
            return await self.reflection.reason(question, initial_answer, context, callbacks.get("on_iteration"))
        elif strategy == ReasoningStrategy.PLAN_AND_SOLVE:
            return await self.plan_solve.reason(question, context, available_tools, callbacks.get("on_step"))
        else:
            raise ValueError(f"Unknown strategy: {strategy}")

    def select_strategy(self, question: str) -> ReasoningStrategy:
        """Auto-select strategy based on question complexity."""
        q_lower = question.lower()
        if any(w in q_lower for w in ["plan", "strategy", "steps", "approach", "how to"]):
            return ReasoningStrategy.PLAN_AND_SOLVE
        elif any(w in q_lower for w in ["complex", "difficult", "multiple", "compare", "evaluate", "decide"]):
            return ReasoningStrategy.TOT
        elif any(w in q_lower for w in ["verify", "check", "correct", "review", "improve"]):
            return ReasoningStrategy.REFLECTION
        else:
            return ReasoningStrategy.COT


__all__ = [
    "ReasoningStrategy",
    "ThoughtNode",
    "ReasoningTrace",
    "ChainOfThought",
    "TreeOfThoughts",
    "SelfReflection",
    "PlanAndSolve",
    "AdvancedReasoner",
]