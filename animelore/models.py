"""
Pydantic models for the AnimeloreGraph system.

Defines the strict ontology (node types, edge types, allowed domain/range
triples) and enforces the namespace-protected ID convention:
``universe::lowercase_snake_case_name``.
"""
from __future__ import annotations

import hashlib
import re
import unicodedata
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple

from pydantic import BaseModel, Field, field_validator, model_validator

# ---------------------------------------------------------------------------
# Enumerations
# ---------------------------------------------------------------------------

class Universe(str, Enum):
    """Supported fictional universes / data domains."""

    one_piece = "one_piece"
    jujutsu_kaisen = "jujutsu_kaisen"
    one_punch_man = "one_punch_man"


class NodeType(str, Enum):
    """Allowed node labels (strict ontology)."""

    character = "Character"
    faction = "Faction"
    ability = "Ability"
    location = "Location"
    event = "Event"


class RelationType(str, Enum):
    """Allowed directed relationship types (strict ontology)."""

    member_of = "MEMBER_OF"
    allied_with = "ALLIED_WITH"
    fought = "FOUGHT"
    wields = "WIELDS"
    occurred_at = "OCCURRED_AT"
    participated_in = "PARTICIPATED_IN"


# ---------------------------------------------------------------------------
# Strict ontology rules
# ---------------------------------------------------------------------------

ONTOLOGY_RULES: Dict[RelationType, Tuple[NodeType, NodeType]] = {
    RelationType.member_of: (NodeType.character, NodeType.faction),
    RelationType.allied_with: (NodeType.character, NodeType.character),
    RelationType.fought: (NodeType.character, NodeType.character),
    RelationType.wields: (NodeType.character, NodeType.ability),
    RelationType.occurred_at: (NodeType.event, NodeType.location),
    RelationType.participated_in: (NodeType.character, NodeType.event),
}

SYMMETRIC_RELATIONS: frozenset[RelationType] = frozenset(
    {RelationType.allied_with, RelationType.fought}
)


def validate_ontology_edge(
    source_type: NodeType,
    relation: RelationType,
    target_type: NodeType,
) -> None:
    """
    Validate that ``(source_type, relation, target_type)`` conforms to the
    strict ontology. Raises ``ValueError`` if invalid.
    """
    expected = ONTOLOGY_RULES.get(relation)
    if expected is None:
        raise ValueError(f"Unknown relation type: {relation!r}")
    expected_src, expected_tgt = expected
    if source_type != expected_src or target_type != expected_tgt:
        raise ValueError(
            f"Ontology violation for {relation.value}: expected "
            f"(:{expected_src.value})-[:{relation.value}]->(:{expected_tgt.value}), "
            f"got (:{source_type.value})-[:{relation.value}]->(:{target_type.value})."
        )


# ---------------------------------------------------------------------------
# ID validation helpers
# ---------------------------------------------------------------------------

_UNIVERSE_PATTERN = "|".join(re.escape(u.value) for u in Universe)
_ID_PATTERN = re.compile(rf"^({_UNIVERSE_PATTERN})::[a-z0-9][a-z0-9_]*$")


def _validate_node_id(value: str) -> str:
    """Raise ValueError if *value* does not match ``universe::snake_case``."""
    if not _ID_PATTERN.match(value):
        raise ValueError(
            f"Node ID '{value}' does not match the required pattern "
            "'universe::lowercase_snake_case_name' "
            "(e.g. 'one_piece::monkey_d_luffy')."
        )
    return value


def build_node_id(universe: Universe | str, name: str) -> str:
    """
    Construct a namespace-protected node ID from a universe and a name.

    Normalises Unicode accents to ASCII and converts to lowercase snake_case.
    Purely non-ASCII names (e.g. Japanese kanji) or symbol-only strings fall
    back to a deterministic hash slug (``entity_<sha256_prefix>``).
    """
    if isinstance(universe, Universe):
        universe_val = universe.value
    else:
        universe_val = Universe(universe).value

    cleaned = name.strip()
    if not cleaned:
        raise ValueError("Node name must not be empty or whitespace-only.")

    ascii_name = (
        unicodedata.normalize("NFKD", cleaned)
        .encode("ascii", "ignore")
        .decode("ascii")
    )
    slug = re.sub(r"[^a-z0-9]+", "_", ascii_name.lower()).strip("_")
    if not slug:
        digest = hashlib.sha256(cleaned.encode("utf-8")).hexdigest()[:10]
        slug = f"entity_{digest}"
    return f"{universe_val}::{slug}"


# ---------------------------------------------------------------------------
# Base node
# ---------------------------------------------------------------------------

class BaseNode(BaseModel):
    """
    Common fields shared by every graph node.

    ``id`` is the canonical namespace-protected identifier.
    ``universe`` is derived automatically from the prefix of ``id``.
    """

    id: str = Field(
        ...,
        description=(
            "Namespace-protected node ID following the pattern "
            "'universe::lowercase_snake_case_name'."
        ),
    )
    node_type: NodeType
    name: str = Field(..., description="Human-readable canonical name.")
    description: Optional[str] = Field(
        default=None, description="Optional free-text description."
    )
    aliases: List[str] = Field(
        default_factory=list,
        description="Alternative names, titles, or epithets for this entity.",
    )
    properties: Dict[str, Any] = Field(
        default_factory=dict,
        description="Additional domain-specific key/value properties.",
    )

    @field_validator("id")
    @classmethod
    def _validate_id(cls, v: str) -> str:
        return _validate_node_id(v)

    @property
    def universe(self) -> Universe:
        """Extract the Universe from the node's ``id`` prefix."""
        prefix = self.id.split("::")[0]
        return Universe(prefix)

    @model_validator(mode="after")
    def _universe_consistent(self) -> "BaseNode":
        """Ensure the id prefix matches a known Universe value."""
        _ = self.universe
        return self


# ---------------------------------------------------------------------------
# Concrete node types
# ---------------------------------------------------------------------------

class CharacterNode(BaseNode):
    """Humanoids, heroes, villains, pirates, sorcerers, entities."""

    node_type: NodeType = NodeType.character


class FactionNode(BaseNode):
    """Organised crews, institutions, military branches."""

    node_type: NodeType = NodeType.faction


class AbilityNode(BaseNode):
    """Power mechanics, specific techniques, magical attributes."""

    node_type: NodeType = NodeType.ability


class LocationNode(BaseNode):
    """Geographic landmarks, cities, planets, islands."""

    node_type: NodeType = NodeType.location


class EventNode(BaseNode):
    """Highly structured incidents, battles, historical arcs."""

    node_type: NodeType = NodeType.event


# ---------------------------------------------------------------------------
# Edges / Relationships
# ---------------------------------------------------------------------------

class Relationship(BaseModel):
    """
    A directed, typed relationship between two nodes.

    Both ``source_id`` and ``target_id`` must satisfy the namespace-protected
    ID convention.  Cross-universe edges are rejected here; node-type
    domain/range triples are enforced by ``validate_ontology_edge`` when
    inserted into ``GraphStore`` and during ``ExtractedTriplet`` validation.
    """

    source_id: str = Field(..., description="Namespace-protected ID of the source node.")
    target_id: str = Field(..., description="Namespace-protected ID of the target node.")
    relation: RelationType
    properties: Dict[str, Any] = Field(default_factory=dict)

    @field_validator("source_id", "target_id")
    @classmethod
    def _validate_ids(cls, v: str) -> str:
        return _validate_node_id(v)

    @property
    def source_universe(self) -> Universe:
        return Universe(self.source_id.split("::")[0])

    @property
    def target_universe(self) -> Universe:
        return Universe(self.target_id.split("::")[0])

    @model_validator(mode="after")
    def _validate_cross_universe(self) -> "Relationship":
        """
        Cross-universe edges are explicitly disallowed to prevent data
        contamination between narrative domains.
        """
        if self.source_universe != self.target_universe:
            raise ValueError(
                f"Cross-universe relationship detected: "
                f"'{self.source_id}' ({self.source_universe.value}) → "
                f"'{self.target_id}' ({self.target_universe.value}). "
                "Cross-universe edges are forbidden."
            )
        return self


# ---------------------------------------------------------------------------
# Extraction schemas (used by the instructor-based LLM extraction layer)
# ---------------------------------------------------------------------------

class ExtractedTriplet(BaseModel):
    """
    A single knowledge-graph triplet produced by an extractor.

    Validates both node/relation enums and directional ontology constraints.
    """

    subject_name: str = Field(
        ..., description="Human-readable name of the subject entity."
    )
    subject_type: NodeType = Field(..., description="Ontology type of the subject.")
    relation: RelationType = Field(..., description="Directed relationship type.")
    object_name: str = Field(
        ..., description="Human-readable name of the object entity."
    )
    object_type: NodeType = Field(..., description="Ontology type of the object.")
    confidence: float = Field(
        default=1.0,
        ge=0.0,
        le=1.0,
        description="Extraction confidence (0–1).",
    )
    evidence: Optional[str] = Field(
        default=None, description="Verbatim source sentence supporting the triplet."
    )
    subject_description: Optional[str] = Field(
        default=None, description="Brief description of the subject if stated in text."
    )
    object_description: Optional[str] = Field(
        default=None, description="Brief description of the object if stated in text."
    )
    subject_aliases: List[str] = Field(
        default_factory=list,
        description="Alternate names or epithets for the subject if stated in text.",
    )
    object_aliases: List[str] = Field(
        default_factory=list,
        description="Alternate names or epithets for the object if stated in text.",
    )
    arc_context: Optional[str] = Field(
        default=None,
        description="Optional story arc or temporal context for this relationship.",
    )

    @model_validator(mode="after")
    def _validate_ontology(self) -> "ExtractedTriplet":
        validate_ontology_edge(self.subject_type, self.relation, self.object_type)
        return self


class ExtractionResult(BaseModel):
    """
    Container for all triplets extracted from a single text passage.

    The ``universe`` field is set externally (not by the LLM) to enforce
    namespace isolation—the model cannot assign a universe.
    """

    universe: Universe = Field(
        ..., description="The universe this passage belongs to (set by caller)."
    )
    source_text: str = Field(..., description="The raw input passage.")
    triplets: List[ExtractedTriplet] = Field(
        default_factory=list,
        description="All extracted knowledge triplets.",
    )
