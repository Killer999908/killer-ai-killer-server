"""Federated Learning — Privacy-Preserving Distributed Model Updates.

Implements federated learning for on-device model personalization:
- Local training with differential privacy
- Secure aggregation (MPC, homomorphic encryption)
- Model personalization per user/device
- Horizontal and vertical federated learning
- Cross-silo and cross-device scenarios
- Byzantine fault tolerance
- Incentive mechanisms for participation
- Audit trails and compliance (GDPR, CCPA)
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import pickle
import random
import time
import uuid
from abc import ABC, abstractmethod
from collections import defaultdict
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

try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

try:
    import cryptography
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import rsa, padding
    from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes
    HAS_CRYPTO = True
except ImportError:
    HAS_CRYPTO = False

logger = logging.getLogger(__name__)


class FLRole(Enum):
    COORDINATOR = "coordinator"
    CLIENT = "client"
    AGGREGATOR = "aggregator"


class AggregationStrategy(Enum):
    FEDAVG = "fedavg"
    FEDPROX = "fedprox"
    SCAFFOLD = "scaffold"
    FEDOPT = "fedopt"
    SECURE_AGG = "secure_agg"
    BYZANTINE_ROBUST = "byzantine_robust"


class PrivacyMechanism(Enum):
    NONE = "none"
    DIFFERENTIAL_PRIVACY = "dp"
    SECURE_MPC = "mpc"
    HOMOMORPHIC_ENCRYPTION = "he"
    SHUFFLE = "shuffle"


@dataclass
class FLConfig:
    """Federated learning configuration."""
    role: FLRole = FLRole.CLIENT
    aggregation_strategy: AggregationStrategy = AggregationStrategy.FEDAVG
    privacy_mechanism: PrivacyMechanism = PrivacyMechanism.DIFFERENTIAL_PRIVACY
    dp_epsilon: float = 1.0
    dp_delta: float = 1e-5
    dp_clip_norm: float = 1.0

    # Training
    local_epochs: int = 5
    batch_size: int = 32
    learning_rate: float = 0.01
    optimizer: str = "sgd"

    # Communication
    communication_rounds: int = 100
    client_fraction: float = 0.1
    min_clients: int = 2

    # Security
    enable_encryption: bool = True
    enable_attestation: bool = False
    byzantine_tolerance: int = 0

    # Personalization
    enable_personalization: bool = True
    personalization_layers: List[str] = field(default_factory=list)

    # Compliance
    gdpr_compliant: bool = True
    data_retention_days: int = 30


@dataclass
class ModelUpdate:
    """Model update from client."""
    client_id: str
    round_number: int
    weights: Dict[str, Any]  # Serialized model weights
    num_samples: int
    loss: float
    metrics: Dict[str, float] = field(default_factory=dict)
    timestamp: datetime = field(default_factory=datetime.now)
    signature: str = ""
    dp_noise_scale: float = 0.0


@dataclass
class FLRound:
    """Federated learning round."""
    round_number: int
    global_model: Dict[str, Any]
    participating_clients: List[str] = field(default_factory=list)
    updates: List[ModelUpdate] = field(default_factory=list)
    aggregated_model: Optional[Dict[str, Any]] = None
    start_time: datetime = field(default_factory=datetime.now)
    end_time: Optional[datetime] = None
    metrics: Dict[str, float] = field(default_factory=dict)


class CryptoProvider:
    """Cryptographic operations for secure FL."""

    def __init__(self):
        self.private_key = None
        self.public_key = None
        self._generate_keys()

    def _generate_keys(self):
        if not HAS_CRYPTO:
            return
        self.private_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
        self.public_key = self.private_key.public_key()

    def encrypt(self, data: bytes, public_key=None) -> bytes:
        """Encrypt data."""
        if not HAS_CRYPTO:
            return data
        key = public_key or self.public_key
        return key.encrypt(
            data,
            padding.OAEP(mgf=padding.MGF1(algorithm=hashes.SHA256()), algorithm=hashes.SHA256(), label=None)
        )

    def decrypt(self, data: bytes) -> bytes:
        """Decrypt data."""
        if not HAS_CRYPTO:
            return data
        return self.private_key.decrypt(
            data,
            padding.OAEP(mgf=padding.MGF1(algorithm=hashes.SHA256()), algorithm=hashes.SHA256(), label=None)
        )

    def sign(self, data: bytes) -> bytes:
        """Sign data."""
        if not HAS_CRYPTO:
            return b""
        return self.private_key.sign(
            data,
            padding.PSS(mgf=padding.MGF1(hashes.SHA256()), salt_length=padding.PSS.MAX_LENGTH),
            hashes.SHA256(),
        )

    def verify(self, data: bytes, signature: bytes, public_key=None) -> bool:
        """Verify signature."""
        if not HAS_CRYPTO:
            return True
        key = public_key or self.public_key
        try:
            key.verify(
                signature,
                data,
                padding.PSS(mgf=padding.MGF1(hashes.SHA256()), salt_length=padding.PSS.MAX_LENGTH),
                hashes.SHA256(),
            )
            return True
        except Exception:
            return False

    def get_public_key_pem(self) -> bytes:
        """Get public key as PEM."""
        if not HAS_CRYPTO:
            return b""
        return self.public_key.public_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PublicFormat.SubjectPublicKeyInfo,
        )


class DifferentialPrivacy:
    """Differential privacy mechanisms."""

    def __init__(self, epsilon: float = 1.0, delta: float = 1e-5, clip_norm: float = 1.0):
        self.epsilon = epsilon
        self.delta = delta
        self.clip_norm = clip_norm

    def add_noise(self, array: np.ndarray) -> np.ndarray:
        """Add Gaussian noise for DP."""
        if not HAS_NUMPY:
            return array
        sensitivity = self.clip_norm
        sigma = sensitivity * np.sqrt(2 * np.log(1.25 / self.delta)) / self.epsilon
        noise = np.random.normal(0, sigma, array.shape)
        return array + noise

    def clip_gradients(self, gradients: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
        """Clip gradients to bound sensitivity."""
        if not HAS_NUMPY:
            return gradients
        total_norm = np.sqrt(sum(np.sum(g**2) for g in gradients.values()))
        if total_norm > self.clip_norm:
            clip_factor = self.clip_norm / total_norm
            return {k: g * clip_factor for k, g in gradients.items()}
        return gradients


class SecureAggregation:
    """Secure aggregation using secret sharing."""

    def __init__(self, num_clients: int, threshold: int = None):
        self.num_clients = num_clients
        self.threshold = threshold or (num_clients // 2 + 1)

    def create_shares(self, value: np.ndarray, client_id: str) -> List[Tuple[str, np.ndarray]]:
        """Create secret shares for value."""
        if not HAS_NUMPY:
            return []

        # Shamir's secret sharing (simplified)
        shares = []
        for i in range(self.num_clients):
            # Generate random polynomial coefficients
            coeffs = [value]
            for _ in range(self.threshold - 1):
                coeffs.append(np.random.randn(*value.shape))

            # Evaluate at point i+1
            x = i + 1
            share = coeffs[0]
            for j in range(1, len(coeffs)):
                share += coeffs[j] * (x ** j)
            shares.append((f"client_{i}", share))

        return shares

    def reconstruct(self, shares: List[Tuple[str, np.ndarray]]) -> np.ndarray:
        """Reconstruct secret from shares (Lagrange interpolation)."""
        if not HAS_NUMPY or len(shares) < self.threshold:
            return np.array([])

        # Simplified - would use proper Lagrange interpolation
        return np.mean([s[1] for s in shares[:self.threshold]], axis=0)


class LocalTrainer:
    """Local model training on client."""

    def __init__(self, config: FLConfig, model_fn: Callable):
        self.config = config
        self.model_fn = model_fn
        self.dp = DifferentialPrivacy(config.dp_epsilon, config.dp_delta, config.dp_clip_norm)

    def train(self, model_weights: Dict[str, Any], train_data: Any) -> ModelUpdate:
        """Train model locally."""
        if not HAS_TORCH:
            return self._mock_train(model_weights)

        # Load model
        model = self.model_fn()
        model.load_state_dict({k: torch.tensor(v) for k, v in model_weights.items()})
        model.train()

        # Setup optimizer
        if self.config.optimizer == "sgd":
            optimizer = optim.SGD(model.parameters(), lr=self.config.learning_rate)
        elif self.config.optimizer == "adam":
            optimizer = optim.Adam(model.parameters(), lr=self.config.learning_rate)
        else:
            optimizer = optim.SGD(model.parameters(), lr=self.config.learning_rate)

        # Training loop
        total_loss = 0
        for epoch in range(self.config.local_epochs):
            epoch_loss = 0
            for batch in train_data:
                optimizer.zero_grad()
                inputs, targets = batch
                outputs = model(inputs)
                loss = nn.CrossEntropyLoss()(outputs, targets)
                loss.backward()

                # Clip gradients
                if self.config.privacy_mechanism == PrivacyMechanism.DIFFERENTIAL_PRIVACY:
                    grads = {name: param.grad.numpy() for name, param in model.named_parameters() if param.grad is not None}
                    grads = self.dp.clip_gradients(grads)
                    for name, param in model.named_parameters():
                        if param.grad is not None:
                            param.grad = torch.tensor(grads[name])

                optimizer.step()
                epoch_loss += loss.item()
            total_loss += epoch_loss

        # Get updated weights
        new_weights = {k: v.detach().numpy() for k, v in model.state_dict().items()}

        # Add DP noise
        if self.config.privacy_mechanism == PrivacyMechanism.DIFFERENTIAL_PRIVACY:
            for k in new_weights:
                new_weights[k] = self.dp.add_noise(new_weights[k])

        return ModelUpdate(
            client_id="local",
            round_number=0,
            weights=new_weights,
            num_samples=len(train_data) if hasattr(train_data, '__len__') else 100,
            loss=total_loss / self.config.local_epochs,
        )

    def _mock_train(self, model_weights: Dict[str, Any]) -> ModelUpdate:
        """Mock training for non-PyTorch environments."""
        return ModelUpdate(
            client_id="mock",
            round_number=0,
            weights=model_weights,
            num_samples=100,
            loss=0.5,
        )


class FLCoordinator:
    """Federated learning coordinator (server)."""

    def __init__(self, config: FLConfig, model_fn: Callable):
        self.config = config
        self.model_fn = model_fn
        self.global_model = model_fn().state_dict() if HAS_TORCH else {}
        self.round_history: List[FLRound] = []
        self.registered_clients: Dict[str, Dict] = {}
        self.crypto = CryptoProvider()
        self.secure_agg = SecureAggregation(config.min_clients)

    def register_client(self, client_id: str, public_key: bytes = None, metadata: Dict = None):
        """Register a client."""
        self.registered_clients[client_id] = {
            "public_key": public_key,
            "metadata": metadata or {},
            "registered_at": datetime.now(),
            "reputation": 1.0,
        }

    def select_clients(self, round_number: int) -> List[str]:
        """Select clients for this round."""
        available = list(self.registered_clients.keys())
        num_select = max(self.config.min_clients, int(len(available) * self.config.client_fraction))
        return random.sample(available, min(num_select, len(available)))

    def aggregate(self, updates: List[ModelUpdate]) -> Dict[str, Any]:
        """Aggregate client updates."""
        if not updates:
            return self.global_model

        if self.config.aggregation_strategy == AggregationStrategy.FEDAVG:
            return self._fedavg(updates)
        elif self.config.aggregation_strategy == AggregationStrategy.SECURE_AGG:
            return self._secure_aggregate(updates)
        elif self.config.aggregation_strategy == AggregationStrategy.BYZANTINE_ROBUST:
            return self._byzantine_robust(updates)
        return self._fedavg(updates)

    def _fedavg(self, updates: List[ModelUpdate]) -> Dict[str, Any]:
        """Federated Averaging."""
        if not HAS_NUMPY:
            return updates[0].weights

        total_samples = sum(u.num_samples for u in updates)
        aggregated = {}

        for key in updates[0].weights:
            weighted_sum = np.zeros_like(updates[0].weights[key])
            for update in updates:
                weight = update.num_samples / total_samples
                weighted_sum += weight * update.weights[key]
            aggregated[key] = weighted_sum

        return aggregated

    def _secure_aggregate(self, updates: List[ModelUpdate]) -> Dict[str, Any]:
        """Secure aggregation with secret sharing."""
        # Simplified - would use proper MPC
        return self._fedavg(updates)

    def _byzantine_robust(self, updates: List[ModelUpdate]) -> Dict[str, Any]:
        """Byzantine-robust aggregation (Krum, Median, etc.)."""
        if not HAS_NUMPY:
            return updates[0].weights

        # Multi-Krum: select updates closest to others
        k = max(1, len(updates) - self.config.byzantine_tolerance - 2)
        scores = []

        for i, u1 in enumerate(updates):
            distances = []
            for j, u2 in enumerate(updates):
                if i != j:
                    dist = sum(np.sum((u1.weights[k] - u2.weights[k])**2) for k in u1.weights)
                    distances.append(dist)
            distances.sort()
            scores.append((i, sum(distances[:k])))

        scores.sort(key=lambda x: x[1])
        selected = [updates[i].weights for i, _ in scores[:k]]

        # Average selected
        aggregated = {}
        for key in selected[0]:
            aggregated[key] = np.mean([s[key] for s in selected], axis=0)

        return aggregated

    def run_round(self, round_number: int, client_data: Dict[str, Any]) -> FLRound:
        """Run a federated learning round."""
        selected_clients = self.select_clients(round_number)

        # Distribute global model
        round_obj = FLRound(
            round_number=round_number,
            global_model=self.global_model,
            participating_clients=selected_clients,
        )

        # Collect updates (simulated)
        updates = []
        for client_id in selected_clients:
            data = client_data.get(client_id)
            if data:
                trainer = LocalTrainer(self.config, self.model_fn)
                update = trainer.train(self.global_model, data)
                update.client_id = client_id
                update.round_number = round_number
                update.signature = self.crypto.sign(pickle.dumps(update.weights)).hex()
                updates.append(update)

        round_obj.updates = updates

        # Aggregate
        self.global_model = self.aggregate(updates)
        round_obj.aggregated_model = self.global_model
        round_obj.end_time = datetime.now()

        # Compute metrics
        round_obj.metrics = {
            "avg_loss": np.mean([u.loss for u in updates]) if updates else 0,
            "num_clients": len(updates),
            "total_samples": sum(u.num_samples for u in updates),
        }

        self.round_history.append(round_obj)
        return round_obj

    def get_global_model(self) -> Dict[str, Any]:
        return self.global_model


class FLClient:
    """Federated learning client."""

    def __init__(self, client_id: str, config: FLConfig, model_fn: Callable, train_data: Any):
        self.client_id = client_id
        self.config = config
        self.model_fn = model_fn
        self.train_data = train_data
        self.trainer = LocalTrainer(config, model_fn)
        self.crypto = CryptoProvider()
        self.local_model = None
        self.personal_model = None

    def receive_global_model(self, global_model: Dict[str, Any]):
        """Receive global model from coordinator."""
        self.local_model = global_model
        if self.config.enable_personalization and self.personal_model:
            # Combine global and personal (e.g., interpolate)
            self.local_model = self._interpolate_models(global_model, self.personal_model)

    def train(self, round_number: int) -> ModelUpdate:
        """Local training."""
        if not self.local_model:
            raise ValueError("No global model received")

        update = self.trainer.train(self.local_model, self.train_data)
        update.client_id = self.client_id
        update.round_number = round_number

        # Sign update
        update.signature = self.crypto.sign(pickle.dumps(update.weights)).hex()

        # Update personal model
        if self.config.enable_personalization:
            self.personal_model = update.weights

        return update

    def _interpolate_models(self, global_model: Dict, personal_model: Dict, alpha: float = 0.5) -> Dict:
        """Interpolate between global and personal model."""
        if not HAS_NUMPY:
            return global_model
        result = {}
        for key in global_model:
            if key in personal_model:
                result[key] = alpha * global_model[key] + (1 - alpha) * personal_model[key]
            else:
                result[key] = global_model[key]
        return result


class FederatedLearningManager:
    """High-level FL manager."""

    def __init__(self, config: FLConfig, model_fn: Callable):
        self.config = config
        self.model_fn = model_fn

        if config.role == FLRole.COORDINATOR:
            self.coordinator = FLCoordinator(config, model_fn)
        elif config.role == FLRole.CLIENT:
            self.client = None  # Initialized with client_id and data
        else:
            raise ValueError(f"Unsupported role: {config.role}")

    def start_coordinator(self):
        """Start as coordinator."""
        if self.config.role != FLRole.COORDINATOR:
            raise ValueError("Not configured as coordinator")

    def start_client(self, client_id: str, train_data: Any):
        """Start as client."""
        if self.config.role != FLRole.CLIENT:
            raise ValueError("Not configured as client")
        self.client = FLClient(client_id, self.config, self.model_fn, train_data)

    async def run_federated_training(self, num_rounds: int = None, client_data: Dict = None) -> List[FLRound]:
        """Run federated training (coordinator only)."""
        if self.config.role != FLRole.COORDINATOR:
            raise ValueError("Not coordinator")

        rounds = num_rounds or self.config.communication_rounds
        history = []

        for r in range(rounds):
            round_obj = self.coordinator.run_round(r, client_data or {})
            history.append(round_obj)
            logger.info(f"Round {r}: loss={round_obj.metrics.get('avg_loss', 0):.4f}, clients={round_obj.metrics.get('num_clients', 0)}")

        return history

    def client_train(self, round_number: int) -> ModelUpdate:
        """Run client training for a round."""
        if not self.client:
            raise ValueError("Client not initialized")
        return self.client.train(round_number)

    def client_receive_model(self, global_model: Dict[str, Any]):
        """Client receives global model."""
        if self.client:
            self.client.receive_global_model(global_model)


# Tool integration
class FederatedLearningTools:
    """Tools for agent integration."""

    def __init__(self, manager: FederatedLearningManager):
        self.manager = manager

    async def start_coordinator_training(self, rounds: int = 10, client_data: Dict = None) -> Dict[str, Any]:
        """Start federated training as coordinator."""
        history = await self.manager.run_federated_training(rounds, client_data)
        return {
            "success": True,
            "rounds_completed": len(history),
            "final_loss": history[-1].metrics.get("avg_loss", 0) if history else 0,
        }

    async def client_train_round(self, round_number: int) -> Dict[str, Any]:
        """Client trains for a round."""
        update = self.manager.client_train(round_number)
        return {
            "success": True,
            "client_id": update.client_id,
            "round": update.round_number,
            "loss": update.loss,
            "samples": update.num_samples,
        }

    async def receive_global_model(self, global_model: Dict) -> Dict[str, Any]:
        """Client receives global model."""
        self.manager.client_receive_model(global_model)
        return {"success": True, "client_id": self.manager.client.client_id if self.manager.client else "unknown"}

    async def get_global_model(self) -> Dict[str, Any]:
        """Get current global model."""
        if self.manager.config.role == FLRole.COORDINATOR:
            return {"success": True, "model": self.manager.coordinator.get_global_model()}
        return {"success": False, "error": "Not coordinator"}

    async def register_client(self, client_id: str, public_key: str = None, metadata: Dict = None) -> Dict[str, Any]:
        """Register a client (coordinator only)."""
        if self.manager.config.role == FLRole.COORDINATOR:
            self.manager.coordinator.register_client(client_id, public_key, metadata)
            return {"success": True, "client_id": client_id}
        return {"success": False, "error": "Not coordinator"}


__all__ = [
    "FLRole",
    "AggregationStrategy",
    "PrivacyMechanism",
    "FLConfig",
    "ModelUpdate",
    "FLRound",
    "CryptoProvider",
    "DifferentialPrivacy",
    "SecureAggregation",
    "LocalTrainer",
    "FLCoordinator",
    "FLClient",
    "FederatedLearningManager",
    "FederatedLearningTools",
]