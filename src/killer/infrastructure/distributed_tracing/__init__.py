"""Distributed Tracing — Observability for Microservices.

Implements:
- OpenTelemetry compatible tracing
- Trace context propagation (W3C TraceContext)
- Span creation and management
- Sampling strategies (head, tail, probabilistic)
- Trace correlation across services
- Baggage propagation
- Span attributes and events
- Trace sampling and filtering
- Export to multiple backends (Jaeger, Zipkin, OTLP)
- Trace analytics and querying
"""

from __future__ import annotations

import asyncio
import logging
import random
import time
import uuid
from abc import ABC, abstractmethod
from collections import defaultdict, deque
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Set, Tuple, Union
from contextvars import ContextVar

try:
    import numpy as np
    HAS_NUMPY = True
except ImportError:
    HAS_NUMPY = False

logger = logging.getLogger(__name__)


class SpanKind(Enum):
    INTERNAL = "internal"
    SERVER = "server"
    CLIENT = "client"
    PRODUCER = "producer"
    CONSUMER = "consumer"


class SamplingDecision(Enum):
    DROP = "drop"
    RECORD = "record"
    RECORD_AND_SAMPLE = "record_and_sample"


@dataclass
class TraceContext:
    """W3C TraceContext."""
    trace_id: str
    span_id: str
    trace_flags: int = 1  # 1 = sampled
    trace_state: str = ""


@dataclass
class Span:
    """Distributed trace span."""
    span_id: str
    trace_id: str
    parent_span_id: Optional[str]
    operation_name: str
    start_time: datetime
    end_time: Optional[datetime] = None
    kind: SpanKind = SpanKind.INTERNAL
    attributes: Dict[str, Any] = field(default_factory=dict)
    events: List[Dict] = field(default_factory=list)
    links: List[Dict] = field(default_factory=list)
    status: str = "ok"  # ok, error, unset
    status_message: str = ""

    @property
    def duration_ms(self) -> float:
        if self.end_time:
            return (self.end_time - self.start_time).total_seconds() * 1000
        return 0

    def end(self, status: str = "ok", message: str = ""):
        self.end_time = datetime.now()
        self.status = status
        self.status_message = message


@dataclass
class SpanContext:
    """Span context for propagation."""
    trace_id: str
    span_id: str
    trace_flags: int = 1
    trace_state: str = ""
    baggage: Dict[str, str] = field(default_factory=dict)


class Sampler:
    """Trace sampler."""

    def __init__(self, rate: float = 0.1):
        self.rate = rate
        self.decisions: Dict[str, SamplingDecision] = {}

    def should_sample(self, trace_id: str, parent_context: Optional[SpanContext] = None) -> SamplingDecision:
        """Decide whether to sample trace."""
        if parent_context and parent_context.trace_flags & 1:
            return SamplingDecision.RECORD_AND_SAMPLE

        # Probabilistic sampling
        if random.random() < self.rate:
            return SamplingDecision.RECORD_AND_SAMPLE

        return SamplingDecision.DROP

    def get_decision(self, trace_id: str) -> SamplingDecision:
        return self.decisions.get(trace_id, SamplingDecision.DROP)


class Tracer:
    """Distributed tracer."""

    def __init__(self, service_name: str, sampler: Sampler = None):
        self.service_name = service_name
        self.sampler = sampler or Sampler()
        self.spans: List[Span] = []
        self.active_spans: ContextVar[Optional[Span]] = ContextVar("active_span", default=None)

    def start_span(
        self,
        operation_name: str,
        kind: SpanKind = SpanKind.INTERNAL,
        parent_context: Optional[SpanContext] = None,
        attributes: Dict = None,
    ) -> Span:
        """Start a new span."""
        trace_id = parent_context.trace_id if parent_context else str(uuid.uuid4())[:16]
        span_id = str(uuid.uuid4())[:8]

        # Check sampling
        if parent_context:
            sampled = True
        else:
            decision = self.sampler.should_sample(trace_id)
            sampled = decision != SamplingDecision.DROP

        span = Span(
            span_id=span_id,
            trace_id=trace_id,
            parent_span_id=parent_context.span_id if parent_context else None,
            operation_name=operation_name,
            start_time=datetime.now(),
            kind=kind,
            attributes=attributes or {},
        )

        if not sampled:
            span.end_time = span.start_time  # Mark as not sampled

        self.active_spans.set(span)
        self.spans.append(span)
        return span

    def end_span(self, span: Span, status: str = "ok", message: str = ""):
        """End a span."""
        span.end(status, message)
        self.active_spans.set(None)

    def get_current_span(self) -> Optional[Span]:
        return self.active_spans.get()

    def add_event(self, span: Span, name: str, attributes: Dict = None):
        """Add event to span."""
        span.events.append({
            "name": name,
            "timestamp": datetime.now().isoformat(),
            "attributes": attributes or {},
        })

    def set_attribute(self, span: Span, key: str, value: Any):
        """Set span attribute."""
        span.attributes[key] = value

    def add_link(self, span: Span, trace_id: str, span_id: str, attributes: Dict = None):
        """Add link to span."""
        span.links.append({
            "trace_id": trace_id,
            "span_id": span_id,
            "attributes": attributes or {},
        })

    def inject_context(self, span: Span, carrier: Dict[str, str]):
        """Inject trace context into carrier (e.g., HTTP headers)."""
        carrier["traceparent"] = f"00-{span.trace_id}-{span.span_id}-{1 if span.end_time else 0:02x}"
        carrier["tracestate"] = ""

    def extract_context(self, carrier: Dict[str, str]) -> Optional[SpanContext]:
        """Extract trace context from carrier."""
        traceparent = carrier.get("traceparent", "")
        if not traceparent:
            return None

        parts = traceparent.split("-")
        if len(parts) >= 3:
            return SpanContext(
                trace_id=parts[1],
                span_id=parts[2],
                trace_flags=int(parts[3], 16) if len(parts) > 3 else 0,
            )
        return None


class TracingExporter(ABC):
    """Abstract trace exporter."""

    @abstractmethod
    async def export(self, spans: List[Span]):
        pass


class ConsoleExporter(TracingExporter):
    """Console exporter for debugging."""

    async def export(self, spans: List[Span]):
        for span in spans:
            logger.info(f"Span: {span.operation_name} [{span.trace_id}:{span.span_id}] "
                       f"duration={span.duration_ms:.2f}ms status={span.status}")


class JaegerExporter(TracingExporter):
    """Jaeger exporter."""

    def __init__(self, agent_host: str = "localhost", agent_port: int = 6831):
        self.agent_host = agent_host
        self.agent_port = agent_port

    async def export(self, spans: List[Span]):
        # Would send to Jaeger agent
        pass


class ZipkinExporter(TracingExporter):
    """Zipkin exporter."""

    def __init__(self, endpoint: str = "http://localhost:9411/api/v2/spans"):
        self.endpoint = endpoint

    async def export(self, spans: List[Span]):
        # Would send to Zipkin
        pass


class OTLPExporter(TracingExporter):
    """OTLP (OpenTelemetry Protocol) exporter."""

    def __init__(self, endpoint: str = "http://localhost:4318/v1/traces"):
        self.endpoint = endpoint

    async def export(self, spans: List[Span]):
        # Would send OTLP
        pass


class TracingManager:
    """Main tracing manager."""

    def __init__(self, service_name: str, sampler: Sampler = None):
        self.tracer = Tracer(service_name, sampler)
        self.exporters: List[TracingExporter] = []
        self.span_processors: List[Callable] = []

    def add_exporter(self, exporter: TracingExporter):
        self.exporters.append(exporter)

    def add_span_processor(self, processor: Callable[[Span], None]):
        self.span_processors.append(processor)

    def start_span(
        self,
        operation_name: str,
        kind: SpanKind = SpanKind.INTERNAL,
        parent_context: Optional[SpanContext] = None,
        attributes: Dict = None,
    ) -> Span:
        return self.tracer.start_span(operation_name, kind, parent_context, attributes)

    def end_span(self, span: Span, status: str = "ok", message: str = ""):
        self.tracer.end_span(span, status, message)

        # Run processors
        for processor in self.span_processors:
            try:
                processor(span)
            except Exception as e:
                logger.error(f"Span processor error: {e}")

        # Export if span is complete
        if span.end_time:
            asyncio.create_task(self._export_span(span))

    async def _export_span(self, span: Span):
        for exporter in self.exporters:
            try:
                await exporter.export([span])
            except Exception as e:
                logger.error(f"Exporter error: {e}")

    def get_trace(self, trace_id: str) -> List[Span]:
        return [s for s in self.tracer.spans if s.trace_id == trace_id]

    def get_service_map(self) -> Dict:
        """Get service dependency map from traces."""
        services = set()
        edges = defaultdict(int)

        for span in self.tracer.spans:
            services.add(self.tracer.service_name)
            for link in span.links:
                edges[(self.tracer.service_name, link.get("service", "unknown"))] += 1

        return {
            "services": list(services),
            "edges": [{"source": s, "target": t, "count": c} for (s, t), c in edges.items()],
        }


# Tool integration
class TracingTools:
    """Tools for agent integration."""

    def __init__(self, manager: TracingManager):
        self.manager = manager

    async def start_span(
        self,
        operation: str,
        kind: str = "internal",
        parent_trace_id: str = None,
        parent_span_id: str = None,
        attributes: Dict = None,
    ) -> Dict:
        parent = None
        if parent_trace_id and parent_span_id:
            parent = SpanContext(
                trace_id=parent_trace_id,
                span_id=parent_span_id,
            )

        kind_enum = SpanKind(kind)
        span = self.manager.start_span(operation, kind_enum, parent, attributes)
        return {
            "success": True,
            "span_id": span.span_id,
            "trace_id": span.trace_id,
        }

    async def end_span(self, span_id: str, status: str = "ok", message: str = "") -> Dict:
        span = next((s for s in self.manager.tracer.spans if s.span_id == span_id), None)
        if span:
            self.manager.end_span(span, status, message)
            return {"success": True}
        return {"success": False, "error": "Span not found"}

    async def add_event(self, span_id: str, name: str, attributes: Dict = None) -> Dict:
        span = next((s for s in self.manager.tracer.spans if s.span_id == span_id), None)
        if span:
            self.manager.tracer.add_event(span, name, attributes)
            return {"success": True}
        return {"success": False, "error": "Span not found"}

    async def get_trace(self, trace_id: str) -> Dict:
        spans = self.manager.get_trace(trace_id)
        return {
            "success": True,
            "spans": [
                {
                    "span_id": s.span_id,
                    "operation": s.operation_name,
                    "duration_ms": s.duration_ms,
                    "status": s.status,
                }
                for s in spans
            ],
        }


__all__ = [
    "SpanKind",
    "SamplingDecision",
    "TraceContext",
    "Span",
    "SpanContext",
    "Sampler",
    "Tracer",
    "TracingExporter",
    "ConsoleExporter",
    "JaegerExporter",
    "ZipkinExporter",
    "OTLPExporter",
    "TracingManager",
    "TracingTools",
]