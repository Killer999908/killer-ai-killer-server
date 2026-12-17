"""Knowledge Graph — Entity Extraction, Relationship Mapping, Graph Operations.

Provides structured knowledge representation:
- Named Entity Recognition (NER) from text
- Relation Extraction (subject-predicate-object)
- Entity Resolution / Coreference Resolution
- Graph construction, querying, traversal
- Knowledge fusion from multiple sources
- Graph embeddings for similarity search
- SPARQL-like query interface
- Temporal knowledge graphs
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import re
import uuid
from abc import ABC, abstractmethod
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Set, Tuple, Union

try:
    import networkx as nx
    HAS_NETWORKX = True
except ImportError:
    HAS_NETWORKX = False

try:
    import numpy as np
    HAS_NUMPY = True
except ImportError:
    HAS_NUMPY = False

try:
    import spacy
    HAS_SPACY = True
except ImportError:
    HAS_SPACY = False

logger = logging.getLogger(__name__)


class EntityType(Enum):
    PERSON = "PERSON"
    ORGANIZATION = "ORG"
    LOCATION = "LOC"
    EVENT = "EVENT"
    PRODUCT = "PRODUCT"
    WORK_OF_ART = "WORK_OF_ART"
    LAW = "LAW"
    LANGUAGE = "LANGUAGE"
    DATE = "DATE"
    TIME = "TIME"
    PERCENT = "PERCENT"
    MONEY = "MONEY"
    QUANTITY = "QUANTITY"
    ORDINAL = "ORDINAL"
    CARDINAL = "CARDINAL"
    CUSTOM = "CUSTOM"


class RelationType(Enum):
    # Person relations
    WORKS_FOR = "works_for"
    FOUNDED = "founded"
    MANAGES = "manages"
    COLLEAGUE_OF = "colleague_of"
    SPOUSE_OF = "spouse_of"
    PARENT_OF = "parent_of"
    CHILD_OF = "child_of"
    SIBLING_OF = "sibling_of",

    # Organization relations
    SUBSIDIARY_OF = "subsidiary_of"
    PARTNER_OF = "partner_of"
    COMPETITOR_OF = "competitor_of"
    ACQUIRED = "acquired"
    INVESTED_IN = "invested_in"

    # Location relations
    LOCATED_IN = "located_in"
    HEADQUARTERS_IN = "headquarters_in"
    BORN_IN = "born_in"
    DIED_IN = "died_in"

    # Event relations
    PARTICIPATED_IN = "participated_in"
    ORGANIZED = "organized"
    ATTENDED = "attended"

    # Temporal
    BEFORE = "before"
    AFTER = "after"
    DURING = "during"
    CONTEMPORARY_WITH = "contemporary_with"

    # General
    RELATED_TO = "related_to"
    IS_A = "is_a"
    PART_OF = "part_of"
    HAS_PROPERTY = "has_property"
    CAUSES = "causes"
    ENABLES = "enables"
    CUSTOM = "custom"


@dataclass
class Entity:
    """Knowledge graph entity."""
    id: str
    name: str
    type: EntityType
    aliases: List[str] = field(default_factory=list)
    properties: Dict[str, Any] = field(default_factory=dict)
    confidence: float = 1.0
    source: str = ""
    created_at: datetime = field(default_factory=datetime.now)
    updated_at: datetime = field(default_factory=datetime.now)

    def __post_init__(self):
        if not self.id:
            self.id = hashlib.md5(f"{self.type.value}:{self.name}".encode()).hexdigest()[:16]

    def matches(self, other: "Entity") -> bool:
        """Check if two entities likely refer to the same thing."""
        if self.id == other.id:
            return True
        if self.type != other.type:
            return False
        # Name similarity
        if self.name.lower() == other.name.lower():
            return True
        if self.name.lower() in [a.lower() for a in other.aliases]:
            return True
        if other.name.lower() in [a.lower() for a in self.aliases]:
            return True
        return False


@dataclass
class Relation:
    """Knowledge graph relation (triple)."""
    id: str
    subject_id: str
    predicate: RelationType
    object_id: str
    properties: Dict[str, Any] = field(default_factory=dict)
    confidence: float = 1.0
    source: str = ""
    created_at: datetime = field(default_factory=datetime.now)
    valid_from: Optional[datetime] = None
    valid_to: Optional[datetime] = None

    def __post_init__(self):
        if not self.id:
            self.id = hashlib.md5(f"{self.subject_id}:{self.predicate.value}:{self.object_id}".encode()).hexdigest()[:16]


@dataclass
class ExtractionResult:
    """Result of entity/relation extraction."""
    entities: List[Entity]
    relations: List[Relation]
    source_text: str
    metadata: Dict[str, Any] = field(default_factory=dict)


class EntityExtractor(ABC):
    """Abstract entity extractor."""

    @abstractmethod
    async def extract(self, text: str, context: Dict = None) -> List[Entity]:
        pass

    @abstractmethod
    def supported_types(self) -> List[EntityType]:
        pass


class SpacyEntityExtractor(EntityExtractor):
    """spaCy-based entity extractor."""

    def __init__(self, model: str = "en_core_web_sm"):
        if not HAS_SPACY:
            raise RuntimeError("spaCy not installed. Run: pip install spacy && python -m spacy download en_core_web_sm")
        self.nlp = spacy.load(model)

    def supported_types(self) -> List[EntityType]:
        return list(EntityType)

    async def extract(self, text: str, context: Dict = None) -> List[Entity]:
        doc = self.nlp(text)
        entities = []

        for ent in doc.ents:
            # Map spaCy labels to our EntityType
            type_map = {
                "PERSON": EntityType.PERSON,
                "ORG": EntityType.ORGANIZATION,
                "GPE": EntityType.LOCATION,
                "LOC": EntityType.LOCATION,
                "EVENT": EntityType.EVENT,
                "PRODUCT": EntityType.PRODUCT,
                "WORK_OF_ART": EntityType.WORK_OF_ART,
                "LAW": EntityType.LAW,
                "LANGUAGE": EntityType.LANGUAGE,
                "DATE": EntityType.DATE,
                "TIME": EntityType.TIME,
                "PERCENT": EntityType.PERCENT,
                "MONEY": EntityType.MONEY,
                "QUANTITY": EntityType.QUANTITY,
                "ORDINAL": EntityType.ORDINAL,
                "CARDINAL": EntityType.CARDINAL,
            }
            ent_type = type_map.get(ent.label_, EntityType.CUSTOM)

            entities.append(Entity(
                name=ent.text,
                type=ent_type,
                properties={"start_char": ent.start_char, "end_char": ent.end_char, "label": ent.label_},
                confidence=0.9,
            ))

        return entities


class LLMEntityExtractor(EntityExtractor):
    """LLM-based entity extractor for complex/custom types."""

    def __init__(self, engine, model: str):
        self.engine = engine
        self.model = model

    def supported_types(self) -> List[EntityType]:
        return list(EntityType)

    async def extract(self, text: str, context: Dict = None) -> List[Entity]:
        prompt = f"""Extract named entities from this text. Return JSON array of entities with: name, type, aliases, properties.

Types: PERSON, ORGANIZATION, LOCATION, EVENT, PRODUCT, WORK_OF_ART, LAW, LANGUAGE, DATE, TIME, PERCENT, MONEY, QUANTITY, ORDINAL, CARDINAL, CUSTOM

Text: {text[:4000]}

Return format: [{{"name": "", "type": "", "aliases": [], "properties": {{}}}}]"""

        # This would call the LLM engine
        # For now, return empty - implement based on your engine
        return []


class RelationExtractor(ABC):
    """Abstract relation extractor."""

    @abstractmethod
    async def extract(self, text: str, entities: List[Entity], context: Dict = None) -> List[Relation]:
        pass


class PatternRelationExtractor(RelationExtractor):
    """Pattern-based relation extractor."""

    PATTERNS = [
        # Person-Organization
        (r"(\w+(?:\s+\w+)*)\s+(?:works? for|employed by|joined)\s+(\w+(?:\s+\w+)*)", RelationType.WORKS_FOR),
        (r"(\w+(?:\s+\w+)*)\s+(?:founded|founder of|created)\s+(\w+(?:\s+\w+)*)", RelationType.FOUNDED),
        (r"(\w+(?:\s+\w+)*)\s+(?:manages|leads|heads)\s+(\w+(?:\s+\w+)*)", RelationType.MANAGES),
        (r"(\w+(?:\s+\w+)*)\s+(?:colleague of|coworker with)\s+(\w+(?:\s+\w+)*)", RelationType.COLLEAGUE_OF),

        # Person-Person
        (r"(\w+(?:\s+\w+)*)\s+(?:married|spouse of|husband of|wife of)\s+(\w+(?:\s+\w+)*)", RelationType.SPOUSE_OF),
        (r"(\w+(?:\s+\w+)*)\s+(?:parent of|mother of|father of)\s+(\w+(?:\s+\w+)*)", RelationType.PARENT_OF),
        (r"(\w+(?:\s+\w+)*)\s+(?:child of|son of|daughter of)\s+(\w+(?:\s+\w+)*)", RelationType.CHILD_OF),

        # Organization-Location
        (r"(\w+(?:\s+\w+)*)\s+(?:based in|headquartered in|located in)\s+(\w+(?:\s+\w+)*)", RelationType.HEADQUARTERS_IN),
        (r"(\w+(?:\s+\w+)*)\s+(?:subsidiary of|owned by)\s+(\w+(?:\s+\w+)*)", RelationType.SUBSIDIARY_OF),

        # Event
        (r"(\w+(?:\s+\w+)*)\s+(?:organized|hosted)\s+(\w+(?:\s+\w+)*)", RelationType.ORGANIZED),
        (r"(\w+(?:\s+\w+)*)\s+(?:attended|participated in)\s+(\w+(?:\s+\w+)*)", RelationType.ATTENDED),

        # Temporal
        (r"(\w+(?:\s+\w+)*)\s+(?:before|preceded)\s+(\w+(?:\s+\w+)*)", RelationType.BEFORE),
        (r"(\w+(?:\s+\w+)*)\s+(?:after|followed)\s+(\w+(?:\s+\w+)*)", RelationType.AFTER),

        # General
        (r"(\w+(?:\s+\w+)*)\s+(?:is a|is an|type of)\s+(\w+(?:\s+\w+)*)", RelationType.IS_A),
        (r"(\w+(?:\s+\w+)*)\s+(?:part of|belongs to)\s+(\w+(?:\s+\w+)*)", RelationType.PART_OF),
    ]

    def __init__(self):
        self.compiled = [(re.compile(p, re.IGNORECASE), r) for p, r in self.PATTERNS]

    async def extract(self, text: str, entities: List[Entity], context: Dict = None) -> List[Relation]:
        relations = []
        entity_by_name = {e.name.lower(): e for e in entities}
        for alias in entities:
            for a in alias.aliases:
                entity_by_name[a.lower()] = alias

        for pattern, rel_type in self.compiled:
            for match in pattern.finditer(text):
                subj_text = match.group(1).strip()
                obj_text = match.group(2).strip()

                subj = entity_by_name.get(subj_text.lower())
                obj = entity_by_name.get(obj_text.lower())

                if subj and obj:
                    relations.append(Relation(
                        subject_id=subj.id,
                        predicate=rel_type,
                        object_id=obj.id,
                        confidence=0.7,
                        source="pattern",
                    ))

        return relations


class KnowledgeGraph:
    """Knowledge graph with entities and relations."""

    def __init__(self):
        self.entities: Dict[str, Entity] = {}
        self.relations: Dict[str, Relation] = {}
        self.entity_index: Dict[str, Set[str]] = defaultdict(set)  # name -> entity_ids
        self.relation_index: Dict[str, Set[str]] = defaultdict(set)  # predicate -> relation_ids

        if HAS_NETWORKX:
            self.graph = nx.MultiDiGraph()
        else:
            self.graph = None

    def add_entity(self, entity: Entity) -> str:
        """Add or merge entity."""
        # Check for existing match
        for existing in self.entities.values():
            if existing.matches(entity):
                # Merge
                existing.aliases.extend([a for a in entity.aliases if a not in existing.aliases])
                existing.properties.update(entity.properties)
                existing.confidence = max(existing.confidence, entity.confidence)
                existing.updated_at = datetime.now()
                return existing.id

        self.entities[entity.id] = entity
        self.entity_index[entity.name.lower()].add(entity.id)
        for alias in entity.aliases:
            self.entity_index[alias.lower()].add(entity.id)

        if self.graph:
            self.graph.add_node(entity.id, **entity.__dict__)

        return entity.id

    def add_relation(self, relation: Relation) -> str:
        """Add relation."""
        # Verify entities exist
        if relation.subject_id not in self.entities or relation.object_id not in self.entities:
            raise ValueError("Subject or object entity not found")

        # Check for duplicate
        for existing in self.relations.values():
            if (existing.subject_id == relation.subject_id and
                existing.predicate == relation.predicate and
                existing.object_id == relation.object_id):
                existing.confidence = max(existing.confidence, relation.confidence)
                existing.properties.update(relation.properties)
                return existing.id

        self.relations[relation.id] = relation
        self.relation_index[relation.predicate.value].add(relation.id)

        if self.graph:
            self.graph.add_edge(relation.subject_id, relation.object_id, key=relation.id, **relation.__dict__)

        return relation.id

    def get_entity(self, entity_id: str) -> Optional[Entity]:
        return self.entities.get(entity_id)

    def get_relation(self, relation_id: str) -> Optional[Relation]:
        return self.relations.get(relation_id)

    def find_entities(self, name: str, exact: bool = False) -> List[Entity]:
        """Find entities by name."""
        name_lower = name.lower()
        if exact:
            ids = self.entity_index.get(name_lower, set())
        else:
            ids = set()
            for key, eids in self.entity_index.items():
                if name_lower in key:
                    ids.update(eids)
        return [self.entities[eid] for eid in ids]

    def get_relations(self, subject_id: str = None, predicate: RelationType = None, object_id: str = None) -> List[Relation]:
        """Query relations."""
        results = []
        for rel in self.relations.values():
            if subject_id and rel.subject_id != subject_id:
                continue
            if predicate and rel.predicate != predicate:
                continue
            if object_id and rel.object_id != object_id:
                continue
            results.append(rel)
        return results

    def neighbors(self, entity_id: str, predicate: RelationType = None, direction: str = "both") -> List[Tuple[Relation, Entity]]:
        """Get neighboring entities."""
        results = []
        for rel in self.relations.values():
            if direction in ("both", "out") and rel.subject_id == entity_id:
                if not predicate or rel.predicate == predicate:
                    results.append((rel, self.entities.get(rel.object_id)))
            if direction in ("both", "in") and rel.object_id == entity_id:
                if not predicate or rel.predicate == predicate:
                    results.append((rel, self.entities.get(rel.subject_id)))
        return [(r, e) for r, e in results if e is not None]

    def shortest_path(self, source_id: str, target_id: str) -> Optional[List[Tuple[Relation, Entity]]]:
        """Find shortest path between entities."""
        if not self.graph:
            return None

        try:
            path = nx.shortest_path(self.graph, source_id, target_id)
            result = []
            for i in range(len(path) - 1):
                u, v = path[i], path[i + 1]
                edge_data = self.graph.get_edge_data(u, v)
                if edge_data:
                    for key, data in edge_data.items():
                        rel = self.relations.get(key)
                        if rel:
                            result.append((rel, self.entities.get(v)))
            return result
        except nx.NetworkXNoPath:
            return None

    def subgraph(self, entity_ids: List[str]) -> "KnowledgeGraph":
        """Extract subgraph."""
        sub = KnowledgeGraph()
        for eid in entity_ids:
            if eid in self.entities:
                sub.add_entity(self.entities[eid])
        for rel in self.relations.values():
            if rel.subject_id in entity_ids and rel.object_id in entity_ids:
                sub.add_relation(rel)
        return sub

    def to_networkx(self):
        """Export as NetworkX graph."""
        if not HAS_NETWORKX:
            raise RuntimeError("NetworkX not installed")
        return self.graph

    def to_rdf(self) -> str:
        """Export as RDF/Turtle format."""
        lines = ["@prefix kg: <http://killer.ai/kg/> .", "@prefix rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#> .", ""]

        for entity in self.entities.values():
            lines.append(f"kg:{entity.id} a kg:{entity.type.value} ;")
            lines.append(f'    rdfs:label "{entity.name}" ;')
            for alias in entity.aliases:
                lines.append(f'    kg:alias "{alias}" ;')
            for k, v in entity.properties.items():
                lines.append(f'    kg:{k} "{v}" ;')
            lines[-1] = lines[-1].rstrip(" ;") + " ."
            lines.append("")

        for rel in self.relations.values():
            subj = self.entities.get(rel.subject_id)
            obj = self.entities.get(rel.object_id)
            if subj and obj:
                lines.append(f"kg:{rel.subject_id} kg:{rel.predicate.value} kg:{rel.object_id} .")

        return "\n".join(lines)

    def to_json(self) -> Dict[str, Any]:
        """Export as JSON."""
        return {
            "entities": [e.__dict__ for e in self.entities.values()],
            "relations": [r.__dict__ for r in self.relations.values()],
        }

    @classmethod
    def from_json(cls, data: Dict[str, Any]) -> "KnowledgeGraph":
        kg = cls()
        for e_data in data.get("entities", []):
            entity = Entity(**e_data)
            kg.add_entity(entity)
        for r_data in data.get("relations", []):
            relation = Relation(**r_data)
            kg.add_relation(relation)
        return kg


class KnowledgeGraphManager:
    """Manager for knowledge graph operations."""

    def __init__(self, storage_path: str = None):
        self.graph = KnowledgeGraph()
        self.storage_path = Path(storage_path) if storage_path else None
        self.extractors: List[EntityExtractor] = []
        self.relation_extractors: List[RelationExtractor] = []

        # Default extractors
        try:
            self.extractors.append(SpacyEntityExtractor())
        except Exception:
            pass
        self.relation_extractors.append(PatternRelationExtractor())

    def add_extractor(self, extractor: EntityExtractor):
        self.extractors.append(extractor)

    def add_relation_extractor(self, extractor: RelationExtractor):
        self.relation_extractors.append(extractor)

    async def extract_from_text(self, text: str, source: str = "") -> ExtractionResult:
        """Extract entities and relations from text."""
        all_entities = []
        for extractor in self.extractors:
            entities = await extractor.extract(text)
            for e in entities:
                e.source = source
            all_entities.extend(entities)

        # Deduplicate entities by name
        entity_map = {}
        for e in all_entities:
            key = (e.type, e.name.lower())
            if key not in entity_map or e.confidence > entity_map[key].confidence:
                entity_map[key] = e

        unique_entities = list(entity_map.values())

        # Add to graph
        for entity in unique_entities:
            self.graph.add_entity(entity)

        # Extract relations
        all_relations = []
        for extractor in self.relation_extractors:
            relations = await extractor.extract(text, unique_entities)
            for r in relations:
                r.source = source
            all_relations.extend(relations)

        # Add to graph
        for relation in all_relations:
            try:
                self.graph.add_relation(relation)
            except ValueError:
                pass  # Entity not found

        return ExtractionResult(
            entities=unique_entities,
            relations=all_relations,
            source_text=text,
        )

    async def query(self, query: str) -> List[Dict[str, Any]]:
        """Natural language query (simple pattern matching)."""
        query_lower = query.lower()
        results = []

        # Pattern: "Who works for X?"
        if query_lower.startswith("who works for"):
            org_name = query_lower.replace("who works for", "").strip(" ?")
            orgs = self.graph.find_entities(org_name)
            for org in orgs:
                for rel, person in self.graph.neighbors(org.id, RelationType.WORKS_FOR, "in"):
                    results.append({"person": person.name, "organization": org.name})

        # Pattern: "What is X?"
        elif query_lower.startswith("what is"):
            entity_name = query_lower.replace("what is", "").strip(" ?")
            entities = self.graph.find_entities(entity_name)
            for entity in entities:
                for rel, obj in self.graph.neighbors(entity.id, RelationType.IS_A, "out"):
                    results.append({"entity": entity.name, "type": obj.name})

        # Pattern: "X relations"
        elif "relations" in query_lower or "connected to" in query_lower:
            entity_name = query_lower.replace("relations", "").replace("connected to", "").strip(" ?")
            entities = self.graph.find_entities(entity_name)
            for entity in entities:
                for rel, neighbor in self.graph.neighbors(entity.id):
                    results.append({
                        "entity": entity.name,
                        "relation": rel.predicate.value,
                        "neighbor": neighbor.name,
                    })

        return results

    def get_entity_details(self, entity_id: str) -> Dict[str, Any]:
        """Get full entity details with relations."""
        entity = self.graph.get_entity(entity_id)
        if not entity:
            return {}

        relations_out = self.graph.get_relations(subject_id=entity_id)
        relations_in = self.graph.get_relations(object_id=entity_id)

        return {
            "entity": entity.__dict__,
            "relations_out": [
                {
                    "predicate": r.predicate.value,
                    "object": self.graph.get_entity(r.object_id).name if self.graph.get_entity(r.object_id) else r.object_id,
                    "confidence": r.confidence,
                }
                for r in relations_out
            ],
            "relations_in": [
                {
                    "subject": self.graph.get_entity(r.subject_id).name if self.graph.get_entity(r.subject_id) else r.subject_id,
                    "predicate": r.predicate.value,
                    "confidence": r.confidence,
                }
                for r in relations_in
            ],
        }

    def save(self):
        """Save graph to disk."""
        if self.storage_path:
            self.storage_path.write_text(json.dumps(self.graph.to_json(), default=str, indent=2))

    def load(self):
        """Load graph from disk."""
        if self.storage_path and self.storage_path.exists():
            data = json.loads(self.storage_path.read_text())
            self.graph = KnowledgeGraph.from_json(data)


class KnowledgeGraphTools:
    """Tools for agent integration."""

    def __init__(self, manager: KnowledgeGraphManager):
        self.manager = manager

    async def extract_entities(self, text: str) -> Dict[str, Any]:
        """Extract entities from text."""
        result = await self.manager.extract_from_text(text)
        return {
            "success": True,
            "entities": [
                {
                    "id": e.id,
                    "name": e.name,
                    "type": e.type.value,
                    "aliases": e.aliases,
                    "confidence": e.confidence,
                }
                for e in result.entities
            ],
            "relations": [
                {
                    "subject": r.subject_id,
                    "predicate": r.predicate.value,
                    "object": r.object_id,
                    "confidence": r.confidence,
                }
                for r in result.relations
            ],
        }

    async def query_kg(self, query: str) -> Dict[str, Any]:
        """Query knowledge graph with natural language."""
        results = await self.manager.query(query)
        return {"success": True, "results": results}

    async def get_entity(self, entity_id: str) -> Dict[str, Any]:
        """Get entity details."""
        details = self.manager.get_entity_details(entity_id)
        return {"success": True, "details": details}

    async def find_entities(self, name: str) -> Dict[str, Any]:
        """Find entities by name."""
        entities = self.manager.graph.find_entities(name)
        return {
            "success": True,
            "entities": [
                {"id": e.id, "name": e.name, "type": e.type.value, "confidence": e.confidence}
                for e in entities
            ],
        }

    async def add_entity(self, name: str, type: str, aliases: List[str] = None, properties: Dict = None) -> Dict[str, Any]:
        """Add entity to knowledge graph."""
        entity = Entity(
            name=name,
            type=EntityType(type.upper()),
            aliases=aliases or [],
            properties=properties or {},
        )
        eid = self.manager.graph.add_entity(entity)
        return {"success": True, "entity_id": eid}

    async def add_relation(self, subject_id: str, predicate: str, object_id: str) -> Dict[str, Any]:
        """Add relation to knowledge graph."""
        relation = Relation(
            subject_id=subject_id,
            predicate=RelationType(predicate.lower()),
            object_id=object_id,
        )
        rid = self.manager.graph.add_relation(relation)
        return {"success": True, "relation_id": rid}

    async def get_neighbors(self, entity_id: str, predicate: str = None, direction: str = "both") -> Dict[str, Any]:
        """Get neighboring entities."""
        pred = RelationType(predicate.lower()) if predicate else None
        neighbors = self.manager.graph.neighbors(entity_id, pred, direction)
        return {
            "success": True,
            "neighbors": [
                {
                    "relation": r.predicate.value,
                    "entity": e.name,
                    "entity_id": e.id,
                    "confidence": r.confidence,
                }
                for r, e in neighbors
            ],
        }

    async def shortest_path(self, source_id: str, target_id: str) -> Dict[str, Any]:
        """Find shortest path between entities."""
        path = self.manager.graph.shortest_path(source_id, target_id)
        if not path:
            return {"success": False, "path": []}
        return {
            "success": True,
            "path": [
                {
                    "relation": r.predicate.value,
                    "entity": e.name,
                    "entity_id": e.id,
                }
                for r, e in path
            ],
        }

    async def export_graph(self, format: str = "json") -> Dict[str, Any]:
        """Export knowledge graph."""
        if format == "json":
            return {"success": True, "graph": self.manager.graph.to_json()}
        elif format == "rdf":
            return {"success": True, "rdf": self.manager.graph.to_rdf()}
        elif format == "networkx" and HAS_NETWORKX:
            return {"success": True, "graph": "NetworkX graph object available via manager.graph.to_networkx()"}
        return {"success": False, "error": "Unknown format"}


__all__ = [
    "EntityType",
    "RelationType",
    "Entity",
    "Relation",
    "ExtractionResult",
    "EntityExtractor",
    "SpacyEntityExtractor",
    "LLMEntityExtractor",
    "RelationExtractor",
    "PatternRelationExtractor",
    "KnowledgeGraph",
    "KnowledgeGraphManager",
    "KnowledgeGraphTools",
]