"""Structural protocols for substituting fakes in place of KillerSystem."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, List, Optional, Protocol

if TYPE_CHECKING:
    from killer.core.config import KillerConfig
    from killer.core.events import EventBus
    from killer.engine._stubs import InferenceEngine
    from killer.security.capabilities import CapabilityPolicy
    from killer.sessions.session import SessionStore
    from killer.tools._stubs import BaseTool
    from killer.tools.storage._stubs import MemoryBackend
    from killer.traces.collector import TraceCollector
    from killer.traces.store import TraceStore


class OrchestratorDeps(Protocol):
    """Minimum surface of KillerSystem that QueryOrchestrator depends on.

    Tests can satisfy this with a lightweight class — no need to construct
    the full KillerSystem dataclass or materialize every subsystem.
    """

    config: KillerConfig
    bus: EventBus
    engine: InferenceEngine
    engine_key: str
    model: str
    agent_name: str
    tools: List[BaseTool]
    memory_backend: Optional[MemoryBackend]
    capability_policy: Optional[CapabilityPolicy]
    rate_limiter: Optional[Any]
    session_store: Optional[SessionStore]
    trace_store: Optional[TraceStore]
    trace_collector: Optional[TraceCollector]  # written by _run_agent

    # Optional attribute (getattr with default) — declared for type clarity.
    _skill_few_shot_examples: Any
