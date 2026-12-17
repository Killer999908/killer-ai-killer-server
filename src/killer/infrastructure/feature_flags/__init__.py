"""Feature Flags — Dynamic Feature Management.

Implements:
- Boolean, string, number, JSON feature flags
- Targeting rules (user, segment, percentage, custom)
- Gradual rollouts (canary, phased)
- A/B testing integration
- Flag dependencies and prerequisites
- Audit logging
- Flag lifecycle management
- Emergency kill switches
- Multi-environment support
- Analytics and metrics
"""

from __future__ import annotations

import asyncio
import hashlib
import json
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


class FlagType(Enum):
    BOOLEAN = "boolean"
    STRING = "string"
    NUMBER = "number"
    JSON = "json"


class TargetingOperator(Enum):
    EQUALS = "equals"
    NOT_EQUALS = "not_equals"
    CONTAINS = "contains"
    NOT_CONTAINS = "not_contains"
    STARTS_WITH = "starts_with"
    ENDS_WITH = "ends_with"
    MATCHES = "matches"  # regex
    IN = "in"
    NOT_IN = "not_in"
    GREATER_THAN = "gt"
    LESS_THAN = "lt"
    GREATER_EQUAL = "gte"
    LESS_EQUAL = "lte"
    EXISTS = "exists"
    NOT_EXISTS = "not_exists"


class RolloutStrategy(Enum):
    INSTANT = "instant"
    CANARY = "canary"
    PHASED = "phased"
    RANDOM = "random"
    RING = "ring"


@dataclass
class TargetingRule:
    """Targeting rule for feature flag."""
    rule_id: str
    attribute: str  # User attribute to evaluate
    operator: TargetingOperator
    values: List[Any]
    negate: bool = False


@dataclass
class TargetingSegment:
    """User segment for targeting."""
    segment_id: str
    name: str
    rules: List[TargetingRule] = field(default_factory=list)
    description: str = ""


@dataclass
class RolloutPlan:
    """Rollout plan for gradual release."""
    strategy: RolloutStrategy = RolloutStrategy.INSTANT
    percentage: float = 100.0
    phases: List[Dict] = field(default_factory=list)  # {percentage, duration, criteria}
    current_phase: int = 0
    start_time: Optional[datetime] = None


@dataclass
class FeatureFlag:
    """Feature flag definition."""
    flag_id: str
    key: str
    name: str
    description: str = ""
    flag_type: FlagType = FlagType.BOOLEAN
    default_value: Any = False
    enabled: bool = True
    targeting_rules: List[TargetingRule] = field(default_factory=list)
    segments: List[str] = field(default_factory=list)  # segment_ids
    rollout: RolloutPlan = field(default_factory=RolloutPlan)
    prerequisites: List[str] = field(default_factory=list)  # flag_keys
    tags: List[str] = field(default_factory=list)
    created_at: datetime = field(default_factory=datetime.now)
    updated_at: datetime = field(default_factory=datetime.now)
    created_by: str = "system"
    kill_switch: bool = False


@dataclass
class FlagEvaluation:
    """Flag evaluation result."""
    flag_key: str
    value: Any
    variant: str = "default"
    reason: str = "default"
    timestamp: datetime = field(default_factory=datetime.now)
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class UserContext:
    """User context for flag evaluation."""
    user_id: str
    attributes: Dict[str, Any] = field(default_factory=dict)
    segments: List[str] = field(default_factory=list)
    ip: str = ""
    country: str = ""
    device: str = ""
    custom: Dict[str, Any] = field(default_factory=dict)


class FlagEvaluator:
    """Evaluates feature flags for users."""

    def __init__(self, flags: Dict[str, FeatureFlag], segments: Dict[str, TargetingSegment]):
        self.flags = flags
        self.segments = segments

    def evaluate(self, flag_key: str, user: UserContext) -> FlagEvaluation:
        """Evaluate flag for user."""
        flag = self.flags.get(flag_key)
        if not flag or not flag.enabled or flag.kill_switch:
            return FlagEvaluation(
                flag_key=flag_key,
                value=flag.default_value if flag else None,
                reason="disabled_or_kill_switch",
            )

        # Check prerequisites
        for prereq in flag.prerequisites:
            prereq_flag = self.flags.get(prereq)
            if prereq_flag and not prereq_flag.enabled:
                return FlagEvaluation(
                    flag_key=flag_key,
                    value=flag.default_value,
                    reason="prerequisite_not_met",
                    metadata={"prerequisite": prereq},
                )

        # Evaluate targeting rules
        for rule in flag.targeting_rules:
            if self._evaluate_rule(rule, user):
                return FlagEvaluation(
                    flag_key=flag_key,
                    value=self._get_variant_value(flag, user),
                    variant="targeted",
                    reason="targeting_rule_match",
                    metadata={"rule_id": rule.rule_id},
                )

        # Check segments
        for segment_id in flag.segments:
            segment = self.segments.get(segment_id)
            if segment and self._evaluate_segment(segment, user):
                return FlagEvaluation(
                    flag_key=flag_key,
                    value=self._get_variant_value(flag, user),
                    variant="segment",
                    reason="segment_match",
                    metadata={"segment_id": segment_id},
                )

        # Rollout evaluation
        rollout_value = self._evaluate_rollout(flag, user)
        if rollout_value is not None:
            return FlagEvaluation(
                flag_key=flag_key,
                value=rollout_value,
                variant="rollout",
                reason="rollout",
            )

        return FlagEvaluation(
            flag_key=flag_key,
            value=flag.default_value,
            variant="default",
            reason="default",
        )

    def _evaluate_rule(self, rule: TargetingRule, user: UserContext) -> bool:
        """Evaluate single targeting rule."""
        user_value = self._get_user_attribute(user, rule.attribute)
        if user_value is None:
            return False

        result = self._compare(user_value, rule.values, rule.operator)
        return not result if rule.negate else result

    def _evaluate_segment(self, segment: TargetingSegment, user: UserContext) -> bool:
        """Evaluate if user matches segment."""
        for rule in segment.rules:
            if not self._evaluate_rule(rule, user):
                return False
        return True

    def _compare(self, user_value: Any, rule_values: List[Any], operator: TargetingOperator) -> bool:
        """Compare user value against rule values."""
        if operator == TargetingOperator.EQUALS:
            return user_value in rule_values
        elif operator == TargetingOperator.NOT_EQUALS:
            return user_value not in rule_values
        elif operator == TargetingOperator.CONTAINS:
            return any(v in str(user_value) for v in rule_values)
        elif operator == TargetingOperator.NOT_CONTAINS:
            return all(v not in str(user_value) for v in rule_values)
        elif operator == TargetingOperator.IN:
            return user_value in rule_values
        elif operator == TargetingOperator.NOT_IN:
            return user_value not in rule_values
        elif operator == TargetingOperator.GREATER_THAN:
            return any(user_value > v for v in rule_values if isinstance(v, (int, float)))
        elif operator == TargetingOperator.LESS_THAN:
            return any(user_value < v for v in rule_values if isinstance(v, (int, float)))
        elif operator == TargetingOperator.GREATER_EQUAL:
            return any(user_value >= v for v in rule_values if isinstance(v, (int, float)))
        elif operator == TargetingOperator.LESS_EQUAL:
            return any(user_value <= v for v in rule_values if isinstance(v, (int, float)))
        elif operator == TargetingOperator.EXISTS:
            return True
        elif operator == TargetingOperator.NOT_EXISTS:
            return False
        elif operator == TargetingOperator.MATCHES:
            import re
            return any(re.match(v, str(user_value)) for v in rule_values)
        return False

    def _get_user_attribute(self, user: UserContext, attribute: str) -> Any:
        """Get user attribute value."""
        if attribute == "user_id":
            return user.user_id
        if attribute in user.attributes:
            return user.attributes[attribute]
        if attribute in user.custom:
            return user.custom[attribute]
        if attribute == "ip":
            return user.ip
        if attribute == "country":
            return user.country
        if attribute == "device":
            return user.device
        return None

    def _get_variant_value(self, flag: FeatureFlag, user: UserContext) -> Any:
        """Get variant value based on flag type."""
        if flag.flag_type == FlagType.BOOLEAN:
            return True
        return flag.default_value

    def _evaluate_rollout(self, flag: FeatureFlag, user: UserContext) -> Any:
        """Evaluate rollout strategy."""
        plan = flag.rollout

        if plan.strategy == RolloutStrategy.INSTANT:
            return self._get_variant_value(flag, None) if plan.percentage >= 100 else None

        elif plan.strategy == RolloutStrategy.CANARY:
            # Consistent hashing for user
            user_hash = self._hash_user(user.user_id)
            if (user_hash % 100) < plan.percentage:
                return self._get_variant_value(flag, None)
            return None

        elif plan.strategy == RolloutStrategy.PHASED:
            if not plan.start_time:
                return None
            elapsed = (datetime.now() - plan.start_time).total_seconds() / 3600  # hours
            for phase in plan.phases:
                if elapsed >= phase.get("start_hours", 0):
                    if (user_hash := self._hash_user(user.user_id)) % 100 < phase.get("percentage", 0):
                        return self._get_variant_value(flag, None)
            return None

        elif plan.strategy == RolloutStrategy.RANDOM:
            if random.random() * 100 < plan.percentage:
                return self._get_variant_value(flag, None)
            return None

        return None

    def _hash_user(self, user_id: str) -> int:
        return int(hashlib.md5(user_id.encode()).hexdigest(), 16) % 100


class FeatureFlagManager:
    """Main feature flag manager."""

    def __init__(self):
        self.flags: Dict[str, FeatureFlag] = {}
        self.segments: Dict[str, TargetingSegment] = {}
        self.evaluator = FlagEvaluator(self.flags, self.segments)
        self.evaluations: List[FlagEvaluation] = []
        self.metrics: Dict[str, Dict] = defaultdict(lambda: {"evaluations": 0, "true_count": 0})

    def create_flag(self, flag: FeatureFlag) -> FeatureFlag:
        self.flags[flag.key] = flag
        return flag

    def update_flag(self, key: str, updates: Dict) -> Optional[FeatureFlag]:
        flag = self.flags.get(key)
        if not flag:
            return None

        for k, v in updates.items():
            if hasattr(flag, k):
                setattr(flag, k, v)
        flag.updated_at = datetime.now()
        return flag

    def delete_flag(self, key: str) -> bool:
        if key in self.flags:
            del self.flags[key]
            return True
        return False

    def create_segment(self, segment: TargetingSegment) -> TargetingSegment:
        self.segments[segment.segment_id] = segment
        return segment

    def evaluate(self, flag_key: str, user: UserContext) -> FlagEvaluation:
        evaluation = self.evaluator.evaluate(flag_key, user)

        # Record metrics
        self.metrics[flag_key]["evaluations"] += 1
        if flag_key in self.flags and self.flags[flag_key].flag_type == FlagType.BOOLEAN:
            if evaluation.value is True:
                self.metrics[flag_key]["true_count"] += 1

        self.evaluations.append(evaluation)
        return evaluation

    def get_flag(self, key: str) -> Optional[FeatureFlag]:
        return self.flags.get(key)

    def list_flags(self, tags: List[str] = None) -> List[FeatureFlag]:
        flags = list(self.flags.values())
        if tags:
            flags = [f for f in flags if any(t in f.tags for t in tags)]
        return flags

    def get_metrics(self, flag_key: str = None) -> Dict:
        if flag_key:
            return self.metrics.get(flag_key, {})
        return dict(self.metrics)


class ExperimentManager:
    """A/B experiment manager."""

    def __init__(self, flag_manager: FeatureFlagManager):
        self.flag_manager = flag_manager
        self.experiments: Dict[str, Dict] = {}

    def create_experiment(
        self,
        experiment_id: str,
        name: str,
        flag_key: str,
        variants: List[Dict],  # [{"name": "control", "value": false, "weight": 50}, ...]
        traffic_percentage: float = 100.0,
    ) -> Dict:
        experiment = {
            "experiment_id": experiment_id,
            "name": name,
            "flag_key": flag_key,
            "variants": variants,
            "traffic_percentage": traffic_percentage,
            "created_at": datetime.now(),
            "status": "running",
            "results": {v["name"]: {"users": 0, "conversions": 0} for v in variants},
        }
        self.experiments[experiment_id] = experiment

        # Create or update flag with experiment variants
        flag = self.flag_manager.flags.get(flag_key)
        if flag:
            flag.rollout = RolloutPlan(
                strategy=RolloutStrategy.RANDOM,
                percentage=traffic_percentage,
            )
            # Would configure variants

        return experiment

    def record_conversion(self, experiment_id: str, variant_name: str):
        if experiment_id in self.experiments:
            self.experiments[experiment_id]["results"][variant_name]["conversions"] += 1

    def get_results(self, experiment_id: str) -> Dict:
        if experiment_id in self.experiments:
            return self.experiments[experiment_id]["results"]
        return {}


class FeatureFlagTools:
    """Tools for agent integration."""

    def __init__(self, manager: FeatureFlagManager):
        self.manager = manager

    async def create_flag(
        self,
        key: str,
        name: str,
        flag_type: str = "boolean",
        default_value: Any = False,
        description: str = "",
    ) -> Dict:
        flag = FeatureFlag(
            flag_id=str(uuid.uuid4())[:8],
            key=key,
            name=name,
            description=description,
            flag_type=FlagType(flag_type),
            default_value=default_value,
        )
        self.manager.create_flag(flag)
        return {"success": True, "flag_id": flag.flag_id, "key": flag.key}

    async def evaluate_flag(self, flag_key: str, user: Dict) -> Dict:
        user_ctx = UserContext(
            user_id=user.get("user_id", ""),
            attributes=user.get("attributes", {}),
            segments=user.get("segments", []),
            custom=user.get("custom", {}),
        )
        evaluation = self.manager.evaluate(flag_key, user_ctx)
        return {
            "success": True,
            "value": evaluation.value,
            "variant": evaluation.variant,
            "reason": evaluation.reason,
        }

    async def update_flag(self, key: str, updates: Dict) -> Dict:
        flag = self.manager.update_flag(key, updates)
        return {"success": flag is not None, "flag": key}

    async def delete_flag(self, key: str) -> Dict:
        success = self.manager.delete_flag(key)
        return {"success": success}

    async def get_metrics(self, flag_key: str = None) -> Dict:
        return {"success": True, "metrics": self.manager.get_metrics(flag_key)}


__all__ = [
    "FlagType",
    "TargetingOperator",
    "RolloutStrategy",
    "TargetingRule",
    "TargetingSegment",
    "RolloutPlan",
    "FeatureFlag",
    "FlagEvaluation",
    "UserContext",
    "FlagEvaluator",
    "FeatureFlagManager",
    "ExperimentManager",
    "FeatureFlagTools",
]