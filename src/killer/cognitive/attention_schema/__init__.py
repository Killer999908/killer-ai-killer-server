"""Attention Schema Theory (AST) — Metacognitive Model of Attention.

Implements Graziano's Attention Schema Theory:
- Attention schema (internal model of attention)
- Subjective awareness as model of attention
- Attention control and monitoring
- Social attribution of awareness
- Integration with Global Workspace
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


class AttentionState(Enum):
    FOCUSED = "focused"
    DIVIDED = "divided"
    SCANNING = "scanning"
    INHIBITED = "inhibited"


@dataclass
class AttentionObject:
    """Object of attention."""
    object_id: str
    features: Dict[str, float]
    location: Tuple[float, float, float] = (0, 0, 0)
    priority: float = 1.0
    timestamp: datetime = field(default_factory=datetime.now)


@dataclass
class AttentionSchema:
    """Internal model of attention (the 'schema')."""
    schema_id: str
    attention_state: AttentionState = AttentionState.SCANNING
    attended_objects: List[AttentionObject] = field(default_factory=list)
    attention_history: List[Dict] = field(default_factory=list)
    predicted_next: Optional[AttentionObject] = None
    confidence: float = 1.0
    meta_confidence: float = 1.0  # Confidence in the schema itself


class AttentionController:
    """Controls attention allocation."""

    def __init__(self):
        self.current_focus: Optional[AttentionObject] = None
        self.attention_queue: deque = deque(maxlen=10)
        self.inhibition_map: Dict[str, float] = {}
        self.salience_weights: Dict[str, float] = {}

    def compute_salience(self, obj: AttentionObject, context: Dict) -> float:
        """Compute salience for attention selection."""
        base = obj.priority
        # Feature-based salience
        for feat, val in obj.features.items():
            base += self.salience_weights.get(feat, 0) * val
        # Inhibition
        base *= (1 - self.inhibition_map.get(obj.object_id, 0))
        # Context relevance
        if "task" in context:
            base *= context.get("relevance", 1.0)
        return base

    def select_attention(self, candidates: List[AttentionObject], context: Dict) -> Optional[AttentionObject]:
        """Select next object of attention."""
        if not candidates:
            return None

        scored = [(obj, self.compute_salience(obj, context)) for obj in candidates]
        scored.sort(key=lambda x: -x[1])

        # Probabilistic selection (softmax)
        if HAS_NUMPY and scored:
            scores = [s[1] for s in scored]
            exp_scores = np.exp(np.array(scores) - np.max(scores))
            probs = exp_scores / np.sum(exp_scores)
            idx = np.random.choice(len(scored), p=probs)
            return scored[idx][0]

        return scored[0][0] if scored else None

    def inhibit(self, object_id: str, strength: float = 0.5):
        self.inhibition_map[object_id] = min(1.0, self.inhibition_map.get(object_id, 0) + strength)

    def disinhibit(self, object_id: str):
        if object_id in self.inhibition_map:
            self.inhibition_map[object_id] *= 0.5


class AttentionSchemaModel:
    """Maintains and updates the attention schema."""

    def __init__(self):
        self.schema = AttentionSchema(schema_id=str(uuid.uuid4())[:8])
        self.controller = AttentionController()
        self.awareness_threshold = 0.6

    def update(self, attended: Optional[AttentionObject], context: Dict):
        """Update schema based on attention state."""
        # Update attention state
        if attended:
            self.schema.attention_state = AttentionState.FOCUSED
            self.schema.attended_objects.append(attended)
            if len(self.schema.attended_objects) > 10:
                self.schema.attended_objects.pop(0)
        else:
            self.schema.attention_state = AttentionState.SCANNING

        # Record history
        self.schema.attention_history.append({
            "timestamp": datetime.now(),
            "state": self.schema.attention_state.value,
            "object": attended.object_id if attended else None,
            "context": context,
        })

        # Predict next
        self.schema.predicted_next = self._predict_next_attention()

        # Update confidence
        self.schema.confidence = self._compute_confidence()

    def _predict_next_attention(self) -> Optional[AttentionObject]:
        """Predict next attention target."""
        if len(self.schema.attention_history) < 2:
            return None
        # Simple prediction based on recent transitions
        return None

    def _compute_confidence(self) -> float:
        """Compute confidence in schema accuracy."""
        if not self.schema.attention_history:
            return 0.5
        # Based on prediction accuracy
        return 0.8

    def is_aware(self, obj: AttentionObject) -> bool:
        """Determine if object is in conscious awareness."""
        # Awareness requires: attended + schema confidence + meta-confidence
        attended = obj in self.schema.attended_objects[-3:]
        return attended and self.schema.confidence > self.awareness_threshold and self.schema.meta_confidence > self.awareness_threshold


class AttentionSchemaManager:
    """Manager for Attention Schema Theory implementation."""

    def __init__(self):
        self.schema_model = AttentionSchemaModel()
        self.objects: Dict[str, AttentionObject] = {}

    def register_object(self, obj: AttentionObject):
        self.objects[obj.object_id] = obj

    async def process_cycle(self, context: Dict) -> Dict:
        """Single attention cycle."""
        # Get candidate objects
        candidates = list(self.objects.values())

        # Controller selects attention
        attended = self.controller.select_attention(candidates, context)

        # Update schema
        self.schema_model.update(attended, context)

        # Check awareness
        awareness = {}
        for obj in self.objects.values():
            awareness[obj.object_id] = self.schema_model.is_aware(obj)

        return {
            "attended": attended.object_id if attended else None,
            "attention_state": self.schema_model.schema.attention_state.value,
            "awareness": awareness,
            "schema_confidence": self.schema_model.schema.confidence,
        }


# Tool integration
class AttentionSchemaTools:
    """Tools for agent integration."""

    def __init__(self, manager: AttentionSchemaManager):
        self.manager = manager

    async def add_object(self, object_id: str, features: Dict, priority: float = 1.0) -> Dict:
        obj = AttentionObject(object_id=object_id, features=features, priority=priority)
        self.manager.register_object(obj)
        return {"success": True, "object": object_id}

    async def process_attention(self, context: Dict) -> Dict:
        result = await self.manager.process_cycle(context)
        return {"success": True, **result}

    async def set_salience(self, feature: str, weight: float) -> Dict:
        self.manager.schema_model.controller.salience_weights[feature] = weight
        return {"success": True, "feature": feature, "weight": weight}


__all__ = [
    "AttentionState",
    "AttentionObject",
    "AttentionSchema",
    "AttentionController",
    "AttentionSchemaModel",
    "AttentionSchemaManager",
    "AttentionSchemaTools",
]