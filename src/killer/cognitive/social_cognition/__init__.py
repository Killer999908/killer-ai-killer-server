"""Social Cognition & Theory of Mind — Understanding Other Agents.

Implements:
- Theory of Mind (ToM) levels (1st, 2nd, 3rd order)
- Belief attribution (false belief tasks)
- Desire and intention inference
- Perspective taking
- Emotion recognition and attribution
- Deception detection
- Cooperation and competition modeling
- Reputation and trust modeling
- Social learning (imitation, emulation, teaching)
- Norm and convention learning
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


class ToMLevel(Enum):
    ZERO = 0      # No ToM (behaviorist)
    FIRST = 1     # "I think X"
    SECOND = 2    # "I think you think X"
    THIRD = 3     # "I think you think I think X"
    HIGHER = 4    # Recursive


class MentalStateType(Enum):
    BELIEF = "belief"
    DESIRE = "desire"
    INTENTION = "intention"
    EMOTION = "emotion"
    KNOWLEDGE = "knowledge"
    GOAL = "goal"


@dataclass
class MentalState:
    """Mental state attribution."""
    agent_id: str
    state_type: MentalStateType
    content: Any
    confidence: float = 1.0
    level: ToMLevel = ToMLevel.FIRST
    source: str = "observation"  # observation, inference, communication
    timestamp: datetime = field(default_factory=datetime.now)


@dataclass
class AgentModel:
    """Model of another agent."""
    agent_id: str
    beliefs: Dict[str, MentalState] = field(default_factory=dict)
    desires: Dict[str, MentalState] = field(default_factory=dict)
    intentions: Dict[str, MentalState] = field(default_factory=dict)
    emotions: Dict[str, MentalState] = field(default_factory=dict)
    personality_traits: Dict[str, float] = field(default_factory=dict)
    trust: float = 0.5
    reputation: float = 0.5
    competence_estimate: float = 0.5


class ToMEngine:
    """Theory of Mind reasoning engine."""

    def __init__(self, max_level: ToMLevel = ToMLevel.SECOND):
        self.max_level = max_level
        self.agent_models: Dict[str, AgentModel] = {}

    def get_or_create_model(self, agent_id: str) -> AgentModel:
        if agent_id not in self.agent_models:
            self.agent_models[agent_id] = AgentModel(agent_id=agent_id)
        return self.agent_models[agent_id]

    def attribute_belief(self, observer_id: str, target_id: str, proposition: str, confidence: float = 1.0):
        """Attribute belief to target agent."""
        model = self.get_or_create_model(target_id)
        model.beliefs[proposition] = MentalState(
            agent_id=target_id,
            state_type=MentalStateType.BELIEF,
            content=proposition,
            confidence=confidence,
            level=ToMLevel.FIRST,
        )

    def attribute_desire(self, observer_id: str, target_id: str, goal: str, confidence: float = 1.0):
        model = self.get_or_create_model(target_id)
        model.desires[goal] = MentalState(
            agent_id=target_id,
            state_type=MentalStateType.DESIRE,
            content=goal,
            confidence=confidence,
        )

    def attribute_intention(self, observer_id: str, target_id: str, plan: str, confidence: float = 1.0):
        model = self.get_or_create_model(target_id)
        model.intentions[plan] = MentalState(
            agent_id=target_id,
            state_type=MentalStateType.INTENTION,
            content=plan,
            confidence=confidence,
        )

    def predict_action(self, target_id: str, context: Dict) -> Optional[str]:
        """Predict target agent's action based on mental states."""
        model = self.get_or_create_model(target_id)

        # Simple: strongest desire + feasible intention
        if model.desires:
            top_desire = max(model.desires.values(), key=lambda d: d.confidence)
            # Check if any intention matches
            for intention in model.intentions.values():
                if intention.content.startswith(top_desire.content):
                    return intention.content
        return None

    def false_belief_test(self, observer_id: str, target_id: str, reality: str, belief: str) -> bool:
        """Test if observer understands target has false belief."""
        model = self.get_or_create_model(target_id)
        target_belief = model.beliefs.get(belief)
        if target_belief:
            return target_belief.content != reality
        return False


class PerspectiveTaking:
    """Perspective taking (visual and conceptual)."""

    def __init__(self):
        self.perspectives: Dict[str, Dict] = {}

    def take_perspective(self, observer_id: str, target_id: str, scene: Dict) -> Dict:
        """Compute what target sees/knows from their perspective."""
        # Visual perspective: occlusion, distance, angle
        # Conceptual perspective: knowledge, beliefs, goals
        perspective = {
            "visible_objects": self._compute_visibility(target_id, scene),
            "known_facts": self._compute_knowledge(target_id, scene),
            "hidden_information": self._compute_hidden(target_id, scene),
        }
        self.perspectives[f"{observer_id}_to_{target_id}"] = perspective
        return perspective

    def _compute_visibility(self, agent_id: str, scene: Dict) -> List[str]:
        # Simplified
        return scene.get("objects", [])

    def _compute_knowledge(self, agent_id: str, scene: Dict) -> List[str]:
        return scene.get("public_facts", [])

    def _compute_hidden(self, agent_id: str, scene: Dict) -> List[str]:
        return scene.get("private_facts", [])


class EmotionRecognition:
    """Emotion recognition and attribution."""

    def __init__(self):
        self.emotion_models: Dict[str, Dict] = {}

    def recognize_emotion(self, agent_id: str, cues: Dict) -> Dict[str, float]:
        """Recognize emotion from facial, vocal, behavioral cues."""
        # Simplified: map cues to emotions
        emotions = {
            "happy": cues.get("smile", 0) + cues.get("laugh", 0),
            "sad": cues.get("frown", 0) + cues.get("tears", 0),
            "angry": cues.get("frown", 0) + cues.get("loud_voice", 0),
            "fearful": cues.get("wide_eyes", 0) + cues.get("tremble", 0),
            "surprised": cues.get("wide_eyes", 0) + cues.get("gasp", 0),
            "disgusted": cues.get("wrinkle_nose", 0),
        }

        # Normalize
        total = sum(emotions.values())
        if total > 0:
            emotions = {k: v/total for k, v in emotions.items()}

        return emotions

    def attribute_emotion(self, observer_id: str, target_id: str, emotion: str, cause: str = ""):
        model = ToMEngine().get_or_create_model(target_id)
        model.emotions[emotion] = MentalState(
            agent_id=target_id,
            state_type=MentalStateType.EMOTION,
            content={"emotion": emotion, "cause": cause},
            confidence=0.8,
        )


class DeceptionDetector:
    """Detect deception and lying."""

    def __init__(self):
        self.deception_cues: Dict[str, float] = {}

    def detect_deception(self, agent_id: str, statement: str, cues: Dict) -> Tuple[bool, float]:
        """Detect if agent is deceiving."""
        # Cues: inconsistency, hesitation, over-detail, avoidance
        deception_score = 0.0

        if cues.get("inconsistent", False):
            deception_score += 0.3
        if cues.get("hesitation", 0) > 0.5:
            deception_score += 0.2
        if cues.get("over_detail", False):
            deception_score += 0.2
        if cues.get("eye_contact_avoidance", False):
            deception_score += 0.2
        if cues.get("micro_expressions", False):
            deception_score += 0.3

        is_deceptive = deception_score > 0.5
        return is_deceptive, deception_score


class SocialLearning:
    """Social learning (imitation, emulation, teaching)."""

    def __init__(self):
        self.demonstrations: Dict[str, List[Dict]] = defaultdict(list)

    def observe_demonstration(self, observer_id: str, demonstrator_id: str, action_sequence: List[Dict]):
        """Record observed demonstration."""
        self.demonstrations[observer_id].append({
            "demonstrator": demonstrator_id,
            "actions": action_sequence,
            "timestamp": datetime.now(),
        })

    def imitate(self, observer_id: str, context: Dict) -> Optional[List[Dict]]:
        """Imitate observed behavior."""
        demos = self.demonstrations.get(observer_id, [])
        if not demos:
            return None

        # Select most relevant demonstration
        recent = demos[-1]
        return recent["actions"]

    def emulate(self, observer_id: str, goal: str) -> Optional[List[Dict]]:
        """Emulate: achieve same goal with own methods."""
        # Find demonstrations achieving similar goal
        for demos in self.demonstrations.values():
            for demo in demos:
                if demo.get("goal") == goal:
                    # Extract goal structure, not exact actions
                    return [{"action": "emulated", "subgoal": sg} for sg in demo.get("subgoals", [])]
        return None

    def teach(self, teacher_id: str, learner_id: str, skill: str, steps: List[Dict]):
        """Teaching: scaffolded demonstration."""
        # Record teaching episode
        self.demonstrations[learner_id].append({
            "demonstrator": teacher_id,
            "actions": steps,
            "teaching": True,
            "skill": skill,
            "timestamp": datetime.now(),
        })


class TrustModel:
    """Trust and reputation modeling."""

    def __init__(self):
        self.trust_values: Dict[Tuple[str, str], float] = defaultdict(lambda: 0.5)
        self.interaction_history: Dict[Tuple[str, str], List[Dict]] = defaultdict(list)

    def update_trust(self, truster_id: str, trustee_id: str, outcome: Dict):
        """Update trust based on interaction outcome."""
        key = (truster_id, trustee_id)
        current = self.trust_values[key]

        # Update based on outcome valence
        valence = outcome.get("valence", 0)  # -1 to 1
        learning_rate = 0.1
        new_trust = current + learning_rate * (valence - current)
        self.trust_values[key] = max(0, min(1, new_trust))

        # Record history
        self.interaction_history[key].append({
            "outcome": outcome,
            "trust": new_trust,
            "timestamp": datetime.now(),
        })

    def get_trust(self, truster_id: str, trustee_id: str) -> float:
        return self.trust_values[(truster_id, trustee_id)]

    def predict_cooperation(self, agent_a: str, agent_b: str) -> float:
        """Predict cooperation probability."""
        trust_ab = self.get_trust(agent_a, agent_b)
        trust_ba = self.get_trust(agent_b, agent_a)
        return (trust_ab + trust_ba) / 2


class NormLearning:
    """Social norm and convention learning."""

    def __init__(self):
        self.norms: Dict[str, Dict] = {}  # context -> {behavior: frequency}

    def observe_behavior(self, context: str, behavior: str, agent_id: str):
        """Observe behavior in context."""
        if context not in self.norms:
            self.norms[context] = defaultdict(int)
        self.norms[context][behavior] += 1

    def get_norm(self, context: str) -> Optional[str]:
        """Get normative behavior for context."""
        if context in self.norms:
            behaviors = self.norms[context]
            if behaviors:
                return max(behaviors, key=behaviors.get)
        return None

    def get_norm_strength(self, context: str, behavior: str) -> float:
        if context in self.norms:
            total = sum(self.norms[context].values())
            return self.norms[context].get(behavior, 0) / max(total, 1)
        return 0.0


class SocialCognitionManager:
    """Main social cognition manager."""

    def __init__(self):
        self.tom = ToMEngine()
        self.perspective = PerspectiveTaking()
        self.emotion = EmotionRecognition()
        self.deception = DeceptionDetector()
        self.social_learning = SocialLearning()
        self.trust = TrustModel()
        self.norms = NormLearning()

    def process_interaction(self, observer_id: str, target_id: str, event: Dict) -> Dict:
        """Process social interaction event."""
        results = {}

        # Update ToM
        if "belief" in event:
            self.tom.attribute_belief(observer_id, target_id, event["belief"])
        if "desire" in event:
            self.tom.attribute_desire(observer_id, target_id, event["desire"])
        if "intention" in event:
            self.tom.attribute_intention(observer_id, target_id, event["intention"])

        # Perspective taking
        if "scene" in event:
            results["perspective"] = self.perspective.take_perspective(observer_id, target_id, event["scene"])

        # Emotion recognition
        if "cues" in event:
            results["emotions"] = self.emotion.recognize_emotion(target_id, event["cues"])

        # Deception detection
        if "statement" in event and "cues" in event:
            results["deception"] = self.deception.detect_deception(target_id, event["statement"], event["cues"])

        # Trust update
        if "outcome" in event:
            self.trust.update_trust(observer_id, target_id, event["outcome"])

        # Norm learning
        if "context" in event and "behavior" in event:
            self.norms.observe_behavior(event["context"], event["behavior"], target_id)

        return results


# Tool integration
class SocialCognitionTools:
    """Tools for agent integration."""

    def __init__(self, manager: SocialCognitionManager):
        self.manager = manager

    async def attribute_belief(self, observer: str, target: str, belief: str, confidence: float = 1.0) -> Dict:
        self.manager.tom.attribute_belief(observer, target, belief, confidence)
        return {"success": True}

    async def predict_action(self, target: str, context: Dict) -> Dict:
        action = self.manager.tom.predict_action(target, context)
        return {"success": True, "predicted_action": action}

    async def perspective_take(self, observer: str, target: str, scene: Dict) -> Dict:
        perspective = self.manager.perspective.take_perspective(observer, target, scene)
        return {"success": True, "perspective": perspective}

    async def recognize_emotion(self, target: str, cues: Dict) -> Dict:
        emotions = self.manager.emotion.recognize_emotion(target, cues)
        return {"success": True, "emotions": emotions}

    async def detect_deception(self, target: str, statement: str, cues: Dict) -> Dict:
        is_deceptive, score = self.manager.deception.detect_deception(target, statement, cues)
        return {"success": True, "deceptive": is_deceptive, "score": score}

    async def get_trust(self, truster: str, trustee: str) -> Dict:
        trust = self.manager.trust.get_trust(truster, trustee)
        return {"success": True, "trust": trust}


__all__ = [
    "ToMLevel",
    "MentalStateType",
    "MentalState",
    "AgentModel",
    "ToMEngine",
    "PerspectiveTaking",
    "EmotionRecognition",
    "DeceptionDetector",
    "SocialLearning",
    "TrustModel",
    "NormLearning",
    "SocialCognitionManager",
    "SocialCognitionTools",
]