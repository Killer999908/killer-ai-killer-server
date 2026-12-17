"""Enhanced Memory — Episodic, Semantic, Procedural Memory Systems.

Implements biologically-inspired memory architecture:
- Episodic Memory: Personal experiences with temporal context
- Semantic Memory: General knowledge and facts
- Procedural Memory: Skills and procedures
- Working Memory: Active short-term storage
- Memory Consolidation: Transfer between systems
- Forgetting Curves: Natural decay and interference
- Reconsolidation: Memory updating on retrieval
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
import pickle
import time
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

try:
    import sqlite3
    HAS_SQLITE = True
except ImportError:
    HAS_SQLITE = False

logger = logging.getLogger(__name__)


class MemoryType(Enum):
    EPISODIC = "episodic"
    SEMANTIC = "semantic"
    PROCEDURAL = "procedural"
    WORKING = "working"


class ConsolidationStatus(Enum):
    FRESH = "fresh"
    CONSOLIDATING = "consolidating"
    CONSOLIDATED = "consolidated"
    RECONSOLIDATING = "reconsolidating"


@dataclass
class MemoryTrace:
    """Base memory trace."""
    id: str
    memory_type: MemoryType
    content: Any
    embedding: Optional[List[float]] = None
    strength: float = 1.0
    created_at: datetime = field(default_factory=datetime.now)
    last_accessed: datetime = field(default_factory=datetime.now)
    access_count: int = 0
    consolidation_status: ConsolidationStatus = ConsolidationStatus.FRESH
    tags: List[str] = field(default_factory=list)
    source: str = ""
    context: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        if not self.id:
            self.id = str(uuid.uuid4())[:8]

    def decay_strength(self, current_time: datetime, half_life_hours: float = 24.0) -> float:
        """Calculate current strength with exponential decay."""
        hours_elapsed = (current_time - self.last_accessed).total_seconds() / 3600
        return self.strength * math.exp(-math.log(2) * hours_elapsed / half_life_hours)

    def access(self):
        """Record access for forgetting curve."""
        self.last_accessed = datetime.now()
        self.access_count += 1
        # Strengthen on access (rehearsal effect)
        self.strength = min(1.0, self.strength * 1.1)


@dataclass
class EpisodicMemory(MemoryTrace):
    """Episodic memory - personal experiences with temporal context."""
    episode_id: str = ""
    timestamp: datetime = field(default_factory=datetime.now)
    location: str = ""
    participants: List[str] = field(default_factory=list)
    emotions: Dict[str, float] = field(default_factory=dict)
    sensory_details: Dict[str, Any] = field(default_factory=dict)
    narrative: str = ""

    def __post_init__(self):
        super().__post_init__()
        self.memory_type = MemoryType.EPISODIC
        if not self.episode_id:
            self.episode_id = self.id


@dataclass
class SemanticMemory(MemoryTrace):
    """Semantic memory - facts and general knowledge."""
    concept: str = ""
    properties: Dict[str, Any] = field(default_factory=dict)
    relations: List[Tuple[str, str, str]] = field(default_factory=list)  # (subject, predicate, object)
    confidence: float = 1.0
    domain: str = ""

    def __post_init__(self):
        super().__post_init__()
        self.memory_type = MemoryType.SEMANTIC


@dataclass
class ProceduralMemory(MemoryTrace):
    """Procedural memory - skills and procedures."""
    skill_name: str = ""
    steps: List[Dict[str, Any]] = field(default_factory=list)
    conditions: List[str] = field(default_factory=list)
    success_rate: float = 0.0
    practice_count: int = 0
    last_practiced: Optional[datetime] = None
    proficiency: float = 0.0

    def __post_init__(self):
        super().__post_init__()
        self.memory_type = MemoryType.PROCEDURAL

    def practice(self, success: bool):
        """Record practice session."""
        self.practice_count += 1
        self.last_practiced = datetime.now()
        if success:
            self.success_rate = (self.success_rate * (self.practice_count - 1) + 1) / self.practice_count
        else:
            self.success_rate = (self.success_rate * (self.practice_count - 1)) / self.practice_count
        self.proficiency = min(1.0, self.proficiency + 0.05)


@dataclass
class WorkingMemoryItem:
    """Item in working memory."""
    content: Any
    priority: float = 1.0
    created_at: datetime = field(default_factory=datetime.now)
    expires_at: Optional[datetime] = None
    rehearsal_count: int = 0

    def is_expired(self) -> bool:
        if self.expires_at:
            return datetime.now() > self.expires_at
        return False


class MemoryStore(ABC):
    """Abstract memory store."""

    @abstractmethod
    async def store(self, trace: MemoryTrace) -> str:
        pass

    @abstractmethod
    async def retrieve(self, trace_id: str) -> Optional[MemoryTrace]:
        pass

    @abstractmethod
    async def query(self, query: Any, top_k: int = 10) -> List[MemoryTrace]:
        pass

    @abstractmethod
    async def delete(self, trace_id: str) -> bool:
        pass


class InMemoryStore(MemoryStore):
    """In-memory storage for development."""

    def __init__(self):
        self.storage: Dict[str, MemoryTrace] = {}

    async def store(self, trace: MemoryTrace) -> str:
        self.storage[trace.id] = trace
        return trace.id

    async def retrieve(self, trace_id: str) -> Optional[MemoryTrace]:
        trace = self.storage.get(trace_id)
        if trace:
            trace.access()
        return trace

    async def query(self, query: Any, top_k: int = 10) -> List[MemoryTrace]:
        # Simple text search
        if isinstance(query, str):
            results = []
            for trace in self.storage.values():
                if query.lower() in str(trace.content).lower():
                    results.append(trace)
            return sorted(results, key=lambda t: t.strength, reverse=True)[:top_k]
        return []

    async def delete(self, trace_id: str) -> bool:
        if trace_id in self.storage:
            del self.storage[trace_id]
            return True
        return False


class SQLiteStore(MemoryStore):
    """SQLite persistent storage."""

    def __init__(self, db_path: str):
        self.db_path = db_path
        self._init_db()

    def _init_db(self):
        conn = sqlite3.connect(self.db_path)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS memories (
                id TEXT PRIMARY KEY,
                memory_type TEXT,
                content TEXT,
                embedding TEXT,
                strength REAL,
                created_at TEXT,
                last_accessed TEXT,
                access_count INTEGER,
                consolidation_status TEXT,
                tags TEXT,
                source TEXT,
                context TEXT,
                metadata TEXT
            )
        """)
        conn.commit()
        conn.close()

    async def store(self, trace: MemoryTrace) -> str:
        conn = sqlite3.connect(self.db_path)
        conn.execute("""
            INSERT OR REPLACE INTO memories VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            trace.id, trace.memory_type.value, json.dumps(trace.content),
            json.dumps(trace.embedding) if trace.embedding else None,
            trace.strength, trace.created_at.isoformat(),
            trace.last_accessed.isoformat(), trace.access_count,
            trace.consolidation_status.value, json.dumps(trace.tags),
            trace.source, json.dumps(trace.context),
            json.dumps({k: v for k, v in trace.__dict__.items()
                       if k not in ['id', 'memory_type', 'content', 'embedding',
                                   'strength', 'created_at', 'last_accessed',
                                   'access_count', 'consolidation_status', 'tags',
                                   'source', 'context']})
        ))
        conn.commit()
        conn.close()
        return trace.id

    async def retrieve(self, trace_id: str) -> Optional[MemoryTrace]:
        conn = sqlite3.connect(self.db_path)
        cursor = conn.execute("SELECT * FROM memories WHERE id = ?", (trace_id,))
        row = cursor.fetchone()
        conn.close()
        if row:
            return self._row_to_trace(row)
        return None

    async def query(self, query: Any, top_k: int = 10) -> List[MemoryTrace]:
        conn = sqlite3.connect(self.db_path)
        if isinstance(query, str):
            cursor = conn.execute(
                "SELECT * FROM memories WHERE content LIKE ? ORDER BY strength DESC LIMIT ?",
                (f"%{query}%", top_k)
            )
        else:
            cursor = conn.execute("SELECT * FROM memories ORDER BY strength DESC LIMIT ?", (top_k,))
        rows = cursor.fetchall()
        conn.close()
        return [self._row_to_trace(r) for r in rows]

    async def delete(self, trace_id: str) -> bool:
        conn = sqlite3.connect(self.db_path)
        cursor = conn.execute("DELETE FROM memories WHERE id = ?", (trace_id,))
        conn.commit()
        conn.close()
        return cursor.rowcount > 0

    def _row_to_trace(self, row) -> MemoryTrace:
        trace = MemoryTrace(
            id=row[0],
            memory_type=MemoryType(row[1]),
            content=json.loads(row[2]),
            embedding=json.loads(row[3]) if row[3] else None,
            strength=row[4],
            created_at=datetime.fromisoformat(row[5]),
            last_accessed=datetime.fromisoformat(row[6]),
            access_count=row[7],
            consolidation_status=ConsolidationStatus(row[8]),
            tags=json.loads(row[9]),
            source=row[10],
            context=json.loads(row[11]),
        )
        # Restore metadata
        meta = json.loads(row[12])
        for k, v in meta.items():
            setattr(trace, k, v)
        return trace


class EpisodicMemorySystem:
    """Episodic memory system."""

    def __init__(self, store: MemoryStore):
        self.store = store
        self.episodes: Dict[str, EpisodicMemory] = {}

    async def encode(self, episode: EpisodicMemory) -> str:
        """Encode new episodic memory."""
        episode.consolidation_status = ConsolidationStatus.FRESH
        await self.store.store(episode)
        self.episodes[episode.id] = episode
        return episode.id

    async def retrieve(self, episode_id: str) -> Optional[EpisodicMemory]:
        """Retrieve and reconsolidate."""
        trace = await self.store.retrieve(episode_id)
        if trace and isinstance(trace, EpisodicMemory):
            trace.consolidation_status = ConsolidationStatus.RECONSOLIDATING
            await self.store.store(trace)
            return trace
        return None

    async def recall_by_time(self, start: datetime, end: datetime) -> List[EpisodicMemory]:
        """Recall episodes in time range."""
        all_traces = await self.store.query("", top_k=1000)
        return [
            e for e in all_traces
            if isinstance(e, EpisodicMemory) and start <= e.timestamp <= end
        ]

    async def recall_by_context(self, location: str = None, participants: List[str] = None) -> List[EpisodicMemory]:
        """Recall by context."""
        all_traces = await self.store.query("", top_k=1000)
        results = []
        for trace in all_traces:
            if isinstance(trace, EpisodicMemory):
                if location and location.lower() in trace.location.lower():
                    results.append(trace)
                if participants and any(p in trace.participants for p in participants):
                    results.append(trace)
        return results


class SemanticMemorySystem:
    """Semantic memory system."""

    def __init__(self, store: MemoryStore):
        self.store = store
        self.concepts: Dict[str, SemanticMemory] = {}

    async def learn(self, concept: str, properties: Dict[str, Any], relations: List[Tuple[str, str, str]] = None) -> str:
        """Learn or update semantic knowledge."""
        existing = self.concepts.get(concept.lower())
        if existing:
            existing.properties.update(properties)
            if relations:
                existing.relations.extend(relations)
            existing.confidence = min(1.0, existing.confidence + 0.1)
            existing.last_accessed = datetime.now()
            await self.store.store(existing)
            return existing.id
        else:
            memory = SemanticMemory(
                concept=concept,
                properties=properties,
                relations=relations or [],
                confidence=0.8,
            )
            await self.store.store(memory)
            self.concepts[concept.lower()] = memory
            return memory.id

    async def query(self, concept: str) -> Optional[SemanticMemory]:
        """Query semantic knowledge."""
        trace = await self.store.retrieve(concept.lower())
        if trace and isinstance(trace, SemanticMemory):
            return trace
        # Try partial match
        all_traces = await self.store.query(concept, top_k=10)
        for trace in all_traces:
            if isinstance(trace, SemanticMemory) and concept.lower() in trace.concept.lower():
                return trace
        return None

    async def infer(self, subject: str, predicate: str) -> List[str]:
        """Infer objects for subject-predicate."""
        trace = await self.query(subject)
        if trace:
            return [obj for s, p, obj in trace.relations if s == subject and p == predicate]
        return []


class ProceduralMemorySystem:
    """Procedural memory system."""

    def __init__(self, store: MemoryStore):
        self.store = store
        self.skills: Dict[str, ProceduralMemory] = {}

    async def learn_skill(self, skill_name: str, steps: List[Dict], conditions: List[str] = None) -> str:
        """Learn a new skill."""
        existing = self.skills.get(skill_name.lower())
        if existing:
            existing.steps = steps
            existing.conditions = conditions or []
            await self.store.store(existing)
            return existing.id
        else:
            memory = ProceduralMemory(
                skill_name=skill_name,
                steps=steps,
                conditions=conditions or [],
            )
            await self.store.store(memory)
            self.skills[skill_name.lower()] = memory
            return memory.id

    async def get_skill(self, skill_name: str) -> Optional[ProceduralMemory]:
        """Get skill procedure."""
        trace = await self.store.retrieve(skill_name.lower())
        if trace and isinstance(trace, ProceduralMemory):
            return trace
        return None

    async def execute_skill(self, skill_name: str, context: Dict = None) -> List[Any]:
        """Execute skill steps."""
        skill = await self.get_skill(skill_name)
        if not skill:
            return []

        results = []
        for step in skill.steps:
            # Execute step (would integrate with tool executor)
            results.append({"step": step, "status": "completed"})

        skill.practice(True)
        await self.store.store(skill)
        return results


class WorkingMemory:
    """Working memory with limited capacity."""

    def __init__(self, capacity: int = 7, decay_seconds: int = 300):
        self.capacity = capacity
        self.decay_seconds = decay_seconds
        self.items: List[WorkingMemoryItem] = []

    def add(self, content: Any, priority: float = 1.0, ttl: int = None) -> bool:
        """Add item to working memory."""
        # Remove expired
        self.items = [i for i in self.items if not i.is_expired()]

        if len(self.items) >= self.capacity:
            # Remove lowest priority
            self.items.sort(key=lambda x: x.priority)
            self.items.pop(0)

        item = WorkingMemoryItem(
            content=content,
            priority=priority,
            expires_at=datetime.now() + timedelta(seconds=ttl or self.decay_seconds),
        )
        self.items.append(item)
        return True

    def get(self, index: int = -1) -> Optional[Any]:
        """Get item (default: most recent)."""
        self.items = [i for i in self.items if not i.is_expired()]
        if self.items:
            item = self.items[index]
            item.rehearsal_count += 1
            return item.content
        return None

    def rehearse(self, index: int = -1) -> bool:
        """Rehearse item to strengthen."""
        self.items = [i for i in self.items if not i.is_expired()]
        if 0 <= abs(index) < len(self.items):
            item = self.items[index]
            item.rehearsal_count += 1
            item.expires_at = datetime.now() + timedelta(seconds=self.decay_seconds * 2)
            return True
        return False

    def clear(self):
        self.items.clear()

    def __len__(self):
        self.items = [i for i in self.items if not i.is_expired()]
        return len(self.items)


class MemoryConsolidator:
    """Handles memory consolidation across systems."""

    def __init__(
        self,
        episodic: EpisodicMemorySystem,
        semantic: SemanticMemorySystem,
        procedural: ProceduralMemorySystem,
    ):
        self.episodic = episodic
        self.semantic = semantic
        self.procedural = procedural

    async def consolidate_episode(self, episode_id: str) -> bool:
        """Consolidate episodic to semantic."""
        episode = await self.episodic.retrieve(episode_id)
        if not episode:
            return False

        # Extract facts from episode
        if episode.narrative:
            # Simple extraction - would use NLP in production
            facts = self._extract_facts(episode.narrative)
            for concept, props in facts.items():
                await self.semantic.learn(concept, props)

        episode.consolidation_status = ConsolidationStatus.CONSOLIDATED
        await self.episodic.store.store(episode)
        return True

    async def consolidate_skill(self, episode_id: str) -> bool:
        """Consolidate episode to procedural skill."""
        episode = await self.episodic.retrieve(episode_id)
        if not episode or not episode.narrative:
            return False

        # Check if episode describes a procedure
        if any(kw in episode.narrative.lower() for kw in ["how to", "steps", "procedure", "method"]):
            steps = self._extract_steps(episode.narrative)
            if steps:
                skill_name = f"skill_from_{episode_id}"
                await self.procedural.learn_skill(skill_name, steps)
                return True
        return False

    def _extract_facts(self, text: str) -> Dict[str, Dict]:
        """Extract facts from text (simplified)."""
        facts = {}
        # Would use NLP in production
        return facts

    def _extract_steps(self, text: str) -> List[Dict]:
        """Extract procedural steps from text."""
        steps = []
        for line in text.split('\n'):
            line = line.strip()
            if line and (line[0].isdigit() or line.startswith('-') or line.startswith('*')):
                steps.append({"action": line, "params": {}})
        return steps

    async def run_consolidation_cycle(self) -> Dict[str, int]:
        """Run full consolidation cycle."""
        stats = {"episodic_to_semantic": 0, "episodic_to_procedural": 0}

        # Get fresh episodic memories
        all_traces = await self.episodic.store.query("", top_k=1000)
        for trace in all_traces:
            if isinstance(trace, EpisodicMemory) and trace.consolidation_status == ConsolidationStatus.FRESH:
                await self.consolidate_episode(trace.id)
                stats["episodic_to_semantic"] += 1

                await self.consolidate_skill(trace.id)
                stats["episodic_to_procedural"] += 1

        return stats


class EnhancedMemoryManager:
    """Unified memory manager."""

    def __init__(self, store: MemoryStore = None):
        self.store = store or InMemoryStore()
        self.episodic = EpisodicMemorySystem(self.store)
        self.semantic = SemanticMemorySystem(self.store)
        self.procedural = ProceduralMemorySystem(self.store)
        self.working = WorkingMemory()
        self.consolidator = MemoryConsolidator(self.episodic, self.semantic, self.procedural)

    async def remember_episode(self, episode: EpisodicMemory) -> str:
        return await self.episodic.encode(episode)

    async def recall_episode(self, episode_id: str) -> Optional[EpisodicMemory]:
        return await self.episodic.retrieve(episode_id)

    async def learn_fact(self, concept: str, properties: Dict, relations: List = None) -> str:
        return await self.semantic.learn(concept, properties, relations)

    async def query_fact(self, concept: str) -> Optional[SemanticMemory]:
        return await self.semantic.query(concept)

    async def learn_skill(self, name: str, steps: List[Dict], conditions: List = None) -> str:
        return await self.procedural.learn_skill(name, steps, conditions)

    async def execute_skill(self, name: str, context: Dict = None) -> List[Any]:
        return await self.procedural.execute_skill(name, context)

    def working_add(self, content: Any, priority: float = 1.0, ttl: int = None) -> bool:
        return self.working.add(content, priority, ttl)

    def working_get(self, index: int = -1) -> Optional[Any]:
        return self.working.get(index)

    async def consolidate(self) -> Dict[str, int]:
        return await self.consolidator.run_consolidation_cycle()

    async def search(self, query: str, memory_types: List[MemoryType] = None, top_k: int = 10) -> List[MemoryTrace]:
        """Search across all memory systems."""
        memory_types = memory_types or list(MemoryType)
        results = []

        for mt in memory_types:
            if mt == MemoryType.WORKING:
                continue
            traces = await self.store.query(query, top_k)
            results.extend(traces)

        return sorted(results, key=lambda t: t.strength, reverse=True)[:top_k]


# Tool integration
class EnhancedMemoryTools:
    """Tools for agent integration."""

    def __init__(self, manager: EnhancedMemoryManager):
        self.manager = manager

    async def store_episode(self, narrative: str, timestamp: str = None, location: str = "",
                            participants: List[str] = None, emotions: Dict = None) -> Dict[str, Any]:
        """Store episodic memory."""
        episode = EpisodicMemory(
            narrative=narrative,
            timestamp=datetime.fromisoformat(timestamp) if timestamp else datetime.now(),
            location=location,
            participants=participants or [],
            emotions=emotions or {},
        )
        eid = await self.manager.remember_episode(episode)
        return {"success": True, "episode_id": eid}

    async def recall_episodes(self, start: str = None, end: str = None, location: str = None,
                              participants: List[str] = None) -> Dict[str, Any]:
        """Recall episodic memories."""
        start_dt = datetime.fromisoformat(start) if start else datetime.min
        end_dt = datetime.fromisoformat(end) if end else datetime.max

        if location or participants:
            episodes = await self.manager.episodic.recall_by_context(location, participants)
        else:
            episodes = await self.manager.episodic.recall_by_time(start_dt, end_dt)

        return {
            "success": True,
            "episodes": [
                {
                    "id": e.id,
                    "timestamp": e.timestamp.isoformat(),
                    "location": e.location,
                    "participants": e.participants,
                    "narrative": e.narrative,
                }
                for e in episodes
            ],
        }

    async def learn_fact(self, concept: str, properties: Dict, relations: List = None) -> Dict[str, Any]:
        """Learn semantic fact."""
        fid = await self.manager.learn_fact(concept, properties, relations)
        return {"success": True, "fact_id": fid}

    async def query_fact(self, concept: str) -> Dict[str, Any]:
        """Query semantic memory."""
        fact = await self.manager.query_fact(concept)
        if fact:
            return {
                "success": True,
                "concept": fact.concept,
                "properties": fact.properties,
                "relations": fact.relations,
                "confidence": fact.confidence,
            }
        return {"success": False, "error": "Not found"}

    async def learn_skill(self, name: str, steps: List[Dict], conditions: List = None) -> Dict[str, Any]:
        """Learn procedural skill."""
        sid = await self.manager.learn_skill(name, steps, conditions)
        return {"success": True, "skill_id": sid}

    async def execute_skill(self, name: str, context: Dict = None) -> Dict[str, Any]:
        """Execute procedural skill."""
        results = await self.manager.execute_skill(name, context)
        return {"success": True, "results": results}

    async def working_memory_add(self, content: Any, priority: float = 1.0, ttl: int = None) -> Dict[str, Any]:
        """Add to working memory."""
        ok = self.manager.working_add(content, priority, ttl)
        return {"success": ok, "capacity": len(self.manager.working)}

    async def working_memory_get(self, index: int = -1) -> Dict[str, Any]:
        """Get from working memory."""
        content = self.manager.working_get(index)
        return {"success": content is not None, "content": content}

    async def search_memory(self, query: str, types: List[str] = None, top_k: int = 10) -> Dict[str, Any]:
        """Search across memory systems."""
        mem_types = [MemoryType(t) for t in types] if types else None
        results = await self.manager.search(query, mem_types, top_k)
        return {
            "success": True,
            "results": [
                {
                    "id": r.id,
                    "type": r.memory_type.value,
                    "content": str(r.content)[:500],
                    "strength": r.strength,
                    "tags": r.tags,
                }
                for r in results
            ],
        }

    async def consolidate_memories(self) -> Dict[str, Any]:
        """Run consolidation cycle."""
        stats = await self.manager.consolidate()
        return {"success": True, "stats": stats}


__all__ = [
    "MemoryType",
    "ConsolidationStatus",
    "MemoryTrace",
    "EpisodicMemory",
    "SemanticMemory",
    "ProceduralMemory",
    "WorkingMemoryItem",
    "MemoryStore",
    "InMemoryStore",
    "SQLiteStore",
    "EpisodicMemorySystem",
    "SemanticMemorySystem",
    "ProceduralMemorySystem",
    "WorkingMemory",
    "MemoryConsolidator",
    "EnhancedMemoryManager",
    "EnhancedMemoryTools",
]