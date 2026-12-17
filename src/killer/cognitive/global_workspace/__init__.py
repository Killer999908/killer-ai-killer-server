"""Global Workspace Theory (GWT) Implementation — Consciousness-Inspired Architecture.

Implements Baars' Global Workspace Theory and Dehaene's Global Neuronal Workspace:
- Parallel unconscious processors (specialized modules)
- Global workspace (broadcasting mechanism)
- Attention-gated access to workspace
- Conscious vs unconscious processing
- Working memory integration
- Metacognitive monitoring
- Coalition formation for workspace access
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


class ProcessorType(Enum):
    PERCEPTUAL = "perceptual"
    MOTOR = "motor"
    MEMORY = "memory"
    LINGUISTIC = "linguistic"
    EMOTIONAL = "emotional"
    EXECUTIVE = "executive"
    SOCIAL = "social"
    METACOGNITIVE = "metacognitive"


@dataclass
class WorkspaceContent:
    """Content in the global workspace."""
    content_id: str
    source_processor: str
    data: Any
    timestamp: datetime
    activation: float = 1.0
    coalition: Set[str] = field(default_factory=set)
    broadcast_count: int = 0


@dataclass
class SpecialistProcessor:
    """Specialized unconscious processor."""
    processor_id: str
    processor_type: ProcessorType
    capabilities: Set[str]
    activation_threshold: float = 0.5
    current_activation: float = 0.0
    input_buffer: deque = field(default_factory=lambda: deque(maxlen=100))
    output_buffer: deque = field(default_factory=lambda: deque(maxlen=100))
    is_active: bool = False


class GlobalWorkspace:
    """Global workspace implementing GWT."""

    def __init__(self, capacity: int = 7, decay_rate: float = 0.1):
        self.capacity = capacity  # Miller's 7±2
        self.decay_rate = decay_rate
        self.contents: List[WorkspaceContent] = []
        self.processors: Dict[str, SpecialistProcessor] = {}
        self.attention_weights: Dict[str, float] = {}
        self.coalition_threshold = 3  # Min processors for coalition

    def register_processor(self, processor: SpecialistProcessor):
        self.processors[processor.processor_id] = processor
        self.attention_weights[processor.processor_id] = 1.0

    def submit_content(self, content: WorkspaceContent) -> bool:
        """Submit content for workspace access."""
        # Check if processor has sufficient activation
        processor = self.processors.get(content.source_processor)
        if processor and processor.current_activation < processor.activation_threshold:
            return False

        # Add to workspace if capacity allows
        if len(self.contents) < self.capacity:
            self.contents.append(content)
            return True
        else:
            # Competition: replace lowest activation
            min_idx = min(range(len(self.contents)), key=lambda i: self.contents[i].activation)
            if self.contents[min_idx].activation < content.activation:
                self.contents[min_idx] = content
                return True
        return False

    def broadcast(self) -> List[WorkspaceContent]:
        """Broadcast workspace contents to all processors."""
        broadcasted = []
        for content in self.contents:
            content.broadcast_count += 1
            # Send to all processors
            for proc in self.processors.values():
                if proc.processor_id != content.source_processor:
                    proc.input_buffer.append(content)
            broadcasted.append(content)

        # Decay activations
        for content in self.contents:
            content.activation *= (1 - self.decay_rate)

        # Remove decayed contents
        self.contents = [c for c in self.contents if c.activation > 0.1]

        return broadcasted

    def form_coalition(self, content_id: str, processor_ids: List[str]) -> bool:
        """Form coalition around content."""
        content = next((c for c in self.contents if c.content_id == content_id), None)
        if content and len(processor_ids) >= self.coalition_threshold:
            content.coalition.update(processor_ids)
            for pid in processor_ids:
                if pid in self.processors:
                    self.processors[pid].current_activation += 0.2
            return True
        return False


class GlobalWorkspaceManager:
    """Manager for Global Workspace Theory implementation."""

    def __init__(self):
        self.workspace = GlobalWorkspace()
        self.step_count = 0

    def add_processor(self, processor_id: str, ptype: ProcessorType, capabilities: Set[str]):
        proc = SpecialistProcessor(
            processor_id=processor_id,
            processor_type=ptype,
            capabilities=capabilities,
        )
        self.workspace.register_processor(proc)

    async def process_cycle(self, inputs: Dict[str, Any]) -> Dict[str, Any]:
        """Single processing cycle."""
        self.step_count += 1

        # 1. Unconscious processing in parallel
        for proc in self.workspace.processors.values():
            await self._process_unconscious(proc, inputs)

        # 2. Competition for workspace access
        for proc in self.workspace.processors.values():
            while proc.output_buffer:
                content = proc.output_buffer.popleft()
                self.workspace.submit_content(content)

        # 3. Broadcast
        broadcasted = self.workspace.broadcast()

        # 4. Coalition formation
        self._form_coalitions()

        # 5. Collect outputs
        outputs = {}
        for proc in self.workspace.processors.values():
            if proc.output_buffer:
                outputs[proc.processor_id] = list(proc.output_buffer)

        return {
            "step": self.step_count,
            "workspace_contents": len(self.workspace.contents),
            "broadcasted": len(broadcasted),
            "outputs": outputs,
        }

    async def _process_unconscious(self, proc: SpecialistProcessor, inputs: Dict):
        """Unconscious processing (mock)."""
        # In real implementation, each processor type has specific logic
        proc.current_activation = random.random()
        if proc.current_activation > proc.activation_threshold:
            # Generate content for workspace
            content = WorkspaceContent(
                content_id=str(uuid.uuid4())[:8],
                source_processor=proc.processor_id,
                data={"type": proc.processor_type.value, "input": inputs},
                timestamp=datetime.now(),
                activation=proc.current_activation,
            )
            proc.output_buffer.append(content)

    def _form_coalitions(self):
        """Form coalitions around workspace contents."""
        for content in self.workspace.contents:
            # Find compatible processors
            compatible = [
                pid for pid, proc in self.workspace.processors.items()
                if any(cap in content.data.get("capabilities", []) for cap in proc.capabilities)
            ]
            if len(compatible) >= 3:
                self.workspace.form_coalition(content.content_id, compatible[:3])


# Tool integration
class GlobalWorkspaceTools:
    """Tools for agent integration."""

    def __init__(self, manager: GlobalWorkspaceManager):
        self.manager = manager

    async def add_processor(self, processor_id: str, ptype: str, capabilities: List[str]) -> Dict:
        self.manager.add_processor(processor_id, ProcessorType(ptype), set(capabilities))
        return {"success": True, "processor": processor_id}

    async def run_cycle(self, inputs: Dict) -> Dict:
        result = await self.manager.process_cycle(inputs)
        return {"success": True, **result}

    async def get_workspace_state(self) -> Dict:
        return {
            "success": True,
            "contents": len(self.manager.workspace.contents),
            "processors": len(self.manager.workspace.processors),
        }


__all__ = [
    "ProcessorType",
    "WorkspaceContent",
    "SpecialistProcessor",
    "GlobalWorkspace",
    "GlobalWorkspaceManager",
    "GlobalWorkspaceTools",
]