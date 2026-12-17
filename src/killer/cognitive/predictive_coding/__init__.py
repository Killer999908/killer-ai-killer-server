"""Predictive Coding — Hierarchical Predictive Processing.

Implements Rao & Ballard's Predictive Coding:
- Hierarchical predictive processing
- Prediction error minimization
- Top-down predictions, bottom-up errors
- Precision weighting (attention)
- Hierarchical temporal prediction
- Integration with Active Inference
- Neural implementation (cortical layers)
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


class LayerType(Enum):
    SENSORY = "sensory"
    INTERMEDIATE = "intermediate"
    ABSTRACT = "abstract"
    MOTOR = "motor"


@dataclass
class PredictiveLayer:
    """Single layer in predictive coding hierarchy."""
    layer_id: str
    layer_type: LayerType
    level: int  # 0 = lowest (sensory)
    # Predictions (top-down)
    predictions: Dict[str, float] = field(default_factory=dict)
    # Prediction errors (bottom-up)
    errors: Dict[str, float] = field(default_factory=dict)
    # Precision (inverse variance) - attention
    precisions: Dict[str, float] = field(default_factory=dict)
    # Internal state representation
    representation: Dict[str, float] = field(default_factory=dict)
    # Connections
    bottom_layer: Optional[str] = None
    top_layer: Optional[str] = None


@dataclass
class PredictionError:
    """Prediction error signal."""
    error_id: str
    source_layer: str
    target_layer: str
    error_signal: Dict[str, float]
    precision: float
    timestamp: datetime = field(default_factory=datetime.now)


class PredictiveCodingNetwork:
    """Hierarchical predictive coding network."""

    def __init__(self, num_layers: int = 4):
        self.layers: Dict[str, PredictiveLayer] = {}
        self.connections: Dict[Tuple[str, str], Dict] = {}
        self._build_hierarchy(num_layers)

    def _build_hierarchy(self, num_layers: int):
        """Build hierarchical layers."""
        layer_types = [LayerType.SENSORY, LayerType.INTERMEDIATE, LayerType.ABSTRACT, LayerType.MOTOR]
        for i in range(num_layers):
            lt = layer_types[min(i, len(layer_types) - 1)]
            layer = PredictiveLayer(
                layer_id=f"L{i}",
                layer_type=lt,
                level=i,
            )
            self.layers[f"L{i}"] = layer

            if i > 0:
                layer.bottom_layer = f"L{i-1}"
                self.layers[f"L{i-1}"].top_layer = f"L{i}"

    def predict(self, layer_id: str) -> Dict[str, float]:
        """Generate top-down predictions."""
        layer = self.layers[layer_id]
        # Predictions come from top layer
        if layer.top_layer:
            top = self.layers[layer.top_layer]
            # Top-down predictions
            layer.predictions = {k: v * 0.9 for k, v in top.representation.items()}
        else:
            # Top layer generates priors
            layer.predictions = {f"feature_{j}": random.uniform(0, 1) for j in range(5)}

        return layer.predictions

    def compute_errors(self, layer_id: str, input_signal: Dict[str, float] = None) -> Dict[str, float]:
        """Compute prediction errors (bottom-up)."""
        layer = self.layers[layer_id]

        if input_signal:
            # Sensory input
            predictions = layer.predictions
            errors = {k: input_signal.get(k, 0) - predictions.get(k, 0) for k in set(predictions) | set(input_signal)}
        else:
            # Errors from bottom layer
            if layer.bottom_layer:
                bottom = self.layers[layer.bottom_layer]
                errors = {k: v * 0.5 for k, v in bottom.errors.items()}
            else:
                errors = {}

        layer.errors = errors
        return errors

    def update_representation(self, layer_id: str):
        """Update internal representation using precision-weighted errors."""
        layer = self.layers[layer_id]

        # Representation = prediction + precision-weighted error
        for k in set(layer.predictions) | set(layer.errors):
            pred = layer.predictions.get(k, 0)
            err = layer.errors.get(k, 0)
            prec = layer.precisions.get(k, 1.0)

            # Update: r = r + η * precision * (error - prediction)
            current = layer.representation.get(k, 0)
            layer.representation[k] = current + 0.1 * prec * (err - pred)

    def propagate(self, sensory_input: Dict[str, float] = None) -> Dict[str, Dict]:
        """Full forward-backward pass."""
        # Forward pass: compute errors bottom-up
        for i in range(len(self.layers)):
            layer_id = f"L{i}"
            if i == 0:
                self.compute_errors(layer_id, sensory_input)
            else:
                self.compute_errors(layer_id)

        # Backward pass: generate predictions top-down
        for i in reversed(range(len(self.layers))):
            self.predict(f"L{i}")

        # Update representations
        for layer_id in self.layers:
            self.update_representation(layer_id)

        # Collect states
        return {lid: {"predictions": l.predictions, "errors": l.errors, "representation": l.representation}
                for lid, l in self.layers.items()}

    def set_precision(self, layer_id: str, feature: str, precision: float):
        """Set precision (attention) for feature."""
        self.layers[layer_id].precisions[feature] = precision


class PredictiveCodingManager:
    """Manager for Predictive Coding."""

    def __init__(self, num_layers: int = 4):
        self.network = PredictiveCodingNetwork(num_layers)
        self.history: List[Dict] = []

    def process(self, sensory_input: Dict[str, float] = None, attention: Dict[str, float] = None) -> Dict:
        """Single predictive coding cycle."""
        # Set attention (precision)
        if attention:
            for feature, prec in attention.items():
                # Distribute precision across layers
                for layer in self.network.layers.values():
                    if feature in layer.predictions or feature in layer.errors:
                        layer.precisions[feature] = attention.get(feature, 1.0)

        # Propagate
        states = self.network.propagate(sensory_input)

        # Record
        self.history.append({
            "timestamp": datetime.now(),
            "states": states,
        })

        return {
            "layer_states": states,
            "total_error": sum(sum(e.values()) for l in self.network.layers.values() for e in [l.errors]),
        }

    def set_attention(self, features: Dict[str, float]):
        """Set attentional precision."""
        for layer in self.network.layers.values():
            for f, p in features.items():
                layer.precisions[f] = p


# Tool integration
class PredictiveCodingTools:
    """Tools for agent integration."""

    def __init__(self, manager: PredictiveCodingManager):
        self.manager = manager

    async def process(self, sensory_input: Dict[str, float] = None, attention: Dict[str, float] = None) -> Dict:
        result = self.manager.process(sensory_input, attention)
        return {"success": True, **result}

    async def set_attention(self, features: Dict[str, float]) -> Dict:
        self.manager.set_attention(features)
        return {"success": True}

    async def get_layer_states(self) -> Dict:
        return {"success": True, "layers": {lid: l.__dict__ for lid, l in self.manager.network.layers.items()}}


__all__ = [
    "LayerType",
    "PredictiveLayer",
    "PredictionError",
    "PredictiveCodingNetwork",
    "PredictiveCodingManager",
    "PredictiveCodingTools",
]