"""
Knowledge extraction layer (free/local & cloud LLMs + deterministic offline extractors).

Includes:
- ``KnowledgeExtractor``: deterministic (``temperature=0.0``), schema-validated
  triplet extraction via ``instructor`` against any OpenAI-compatible provider
  (Ollama, Gemini free tier, Groq, OpenRouter, HuggingFace, OpenAI, Custom).
- ``extract_chunks``: section-aware Markdown chunk extraction with deduplication.
- ``extract_infobox_to_graph``: zero-LLM structured extraction from Fandom infoboxes.
- ``HeuristicExtractor``: zero-LLM offline regex extractor for demos and tests.

The ``universe`` is **always** set by the caller — never inferred by an LLM.
"""
from __future__ import annotations

import logging
import re
from typing import Any, Dict, List, Optional, Tuple

from pydantic import BaseModel, Field, ValidationError

from .entity_resolution import AliasResolver
from .llm import LLMConfig, LLMProvider, build_instructor_client, resolve_llm_config
from .models import (
    AbilityNode,
    BaseNode,
    CharacterNode,
    EventNode,
    ExtractedTriplet,
    ExtractionResult,
    FactionNode,
    LocationNode,
    NodeType,
    Relationship,
    RelationType,
    Universe,
    build_node_id,
)
from .scraper import ScrapedArticle, chunk_markdown

logger = logging.getLogger(__name__)

_TYPE_TO_CLS: Dict[NodeType, type[BaseNode]] = {
    NodeType.character: CharacterNode,
    NodeType.faction: FactionNode,
    NodeType.ability: AbilityNode,
    NodeType.location: LocationNode,
    NodeType.event: EventNode,
}

_SYSTEM_PROMPT = """\
You are a precise knowledge-graph extraction assistant.
Given a passage from a fictional universe, extract ALL factual relationships
as structured triplets. You MUST:
- Only use the allowed NodeTypes: Character, Faction, Ability, Location, Event.
- Only use the allowed RelationTypes with these EXACT directional types:
  - Character -> MEMBER_OF -> Faction
  - Character -> ALLIED_WITH -> Character
  - Character -> FOUGHT -> Character
  - Character -> WIELDS -> Ability
  - Event -> OCCURRED_AT -> Location
  - Character -> PARTICIPATED_IN -> Event
- Never invent new node or relationship types.
- Populate subject_description / object_description when briefly stated in text.
- Populate subject_aliases / object_aliases when alternate names or epithets are stated.
- Set confidence to a value between 0.0 and 1.0.
- Populate evidence with the verbatim sentence that supports each triplet.
Return ONLY valid JSON matching the schema — no prose.
"""

_USER_PROMPT_TEMPLATE = """\
Universe: {universe}

Passage:
\"\"\"
{text}
\"\"\"

Extract all knowledge-graph triplets from the passage above.
"""


class _TripletList(BaseModel):
    triplets: List[ExtractedTriplet] = Field(default_factory=list)


def _dedupe_triplets(triplets: List[ExtractedTriplet]) -> List[ExtractedTriplet]:
    """Deduplicate triplets by normalized ``(subject, relation, object)`` keeping best."""
    best: Dict[Tuple[str, str, str], ExtractedTriplet] = {}
    for t in triplets:
        key = (
            t.subject_name.strip().lower(),
            t.relation.value,
            t.object_name.strip().lower(),
        )
        prev = best.get(key)
        if prev is None or t.confidence > prev.confidence:
            best[key] = t
    return list(best.values())


class KnowledgeExtractor:
    """
    Extracts structured ``ExtractionResult`` objects from raw text passages
    using any OpenAI-compatible model via the ``instructor`` library.
    """

    DEFAULT_MODEL = "qwen2.5:7b"

    def __init__(
        self,
        model: Optional[str] = None,
        api_key: Optional[str] = None,
        min_confidence: float = 0.5,
        provider: Optional[LLMProvider | str] = None,
        base_url: Optional[str] = None,
        llm_config: Optional[LLMConfig] = None,
        max_retries: int = 2,
    ) -> None:
        self.llm_config = llm_config or resolve_llm_config(
            provider=provider,
            model=model,
            api_key=api_key if provider is not None or base_url is not None else None,
            base_url=base_url,
            openai_api_key=api_key if provider is None and base_url is None else None,
            max_retries=max_retries,
        )
        self.model = model or self.llm_config.effective_model("extraction")
        self.min_confidence = min_confidence
        self._client = self._build_client(self.llm_config)

    @staticmethod
    def _build_client(config: LLMConfig) -> Optional[Any]:
        """Build the instructor-patched OpenAI-compatible client."""
        return build_instructor_client(config)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def extract(
        self,
        text: str,
        universe: Universe,
    ) -> ExtractionResult:
        """
        Extract knowledge-graph triplets from *text* for the given *universe*.

        The LLM call uses ``temperature=0.0`` for deterministic output.
        Cross-universe contamination is prevented because ``universe`` is
        always injected by the caller.
        """
        if self._client is None:
            raise RuntimeError(
                "KnowledgeExtractor requires 'instructor' and 'openai' packages "
                "(plus a configured free/local provider like Ollama, Gemini, Groq, "
                "OpenRouter, or OpenAI). Install with: pip install instructor openai"
            )

        prompt = _USER_PROMPT_TEMPLATE.format(
            universe=universe.value,
            text=text,
        )

        model_name = getattr(self, "model", self.DEFAULT_MODEL)
        response: _TripletList = self._client.chat.completions.create(
            model=model_name,
            response_model=_TripletList,
            temperature=0.0,  # deterministic extraction
            messages=[
                {"role": "system", "content": _SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
        )

        min_conf = getattr(self, "min_confidence", 0.5)
        filtered = [t for t in response.triplets if t.confidence >= min_conf]

        return ExtractionResult(
            universe=universe,
            source_text=text,
            triplets=filtered,
        )

    def extract_chunks(
        self,
        text: str,
        universe: Universe,
        max_tokens: int = 1200,
        overlap_tokens: int = 150,
        article_title: Optional[str] = None,
    ) -> ExtractionResult:
        """
        Chunk long Markdown text with section headers and extract across all chunks.

        Triplets are deduplicated across overlapping chunks keeping the highest
        confidence version.
        """
        chunks = chunk_markdown(
            text,
            max_tokens=max_tokens,
            overlap_tokens=overlap_tokens,
            article_title=article_title,
        )
        if not chunks:
            return ExtractionResult(universe=universe, source_text=text, triplets=[])

        all_triplets: List[ExtractedTriplet] = []
        for chunk in chunks:
            result = self.extract(chunk.text, universe)
            all_triplets.extend(result.triplets)

        return ExtractionResult(
            universe=universe,
            source_text=text,
            triplets=_dedupe_triplets(all_triplets),
        )

    def extraction_to_graph_objects(
        self,
        result: ExtractionResult,
        alias_resolver: Optional[AliasResolver] = None,
        source_url: Optional[str] = None,
    ) -> tuple[list[BaseNode], list[Relationship]]:
        """
        Convert an ``ExtractionResult`` into concrete ``BaseNode`` instances
        and ``Relationship`` objects ready for insertion into a ``GraphStore``.

        Handles entity deduplication, alias resolution, description/alias
        propagation, and malformed-name skipping without aborting the passage.
        """
        universe = result.universe
        nodes: dict[str, BaseNode] = {}
        relationships: list[Relationship] = []

        def _get_or_create(
            name: str,
            node_type: NodeType,
            description: Optional[str] = None,
            aliases: Optional[List[str]] = None,
        ) -> Optional[str]:
            if not name or not name.strip():
                logger.warning("Skipping triplet entity with empty name.")
                return None
            if alias_resolver is not None:
                resolved = alias_resolver.resolve(universe, name)
                if resolved:
                    return resolved
            try:
                nid = build_node_id(universe, name)
            except ValueError as exc:
                logger.warning("Skipping invalid entity name %r: %s", name, exc)
                return None

            clean_aliases = [a.strip() for a in (aliases or []) if a and a.strip()]
            if nid not in nodes:
                node_cls = _TYPE_TO_CLS[node_type]
                try:
                    nodes[nid] = node_cls(
                        id=nid,
                        node_type=node_type,
                        name=name.strip(),
                        description=description.strip() if description else None,
                        aliases=clean_aliases,
                    )
                except ValidationError as exc:
                    logger.warning("Skipping invalid node %r: %s", nid, exc)
                    return None
            else:
                existing = nodes[nid]
                if description and not existing.description:
                    existing.description = description.strip()
                for alias in clean_aliases:
                    if alias not in existing.aliases:
                        existing.aliases.append(alias)
            return nid

        for triplet in result.triplets:
            src_id = _get_or_create(
                triplet.subject_name,
                triplet.subject_type,
                description=triplet.subject_description,
                aliases=triplet.subject_aliases,
            )
            tgt_id = _get_or_create(
                triplet.object_name,
                triplet.object_type,
                description=triplet.object_description,
                aliases=triplet.object_aliases,
            )
            if not src_id or not tgt_id:
                continue

            props: Dict[str, Any] = {"confidence": triplet.confidence}
            if triplet.evidence:
                props["evidence"] = triplet.evidence
            if triplet.arc_context:
                props["arc_context"] = triplet.arc_context
            if source_url:
                props["source_url"] = source_url

            try:
                rel = Relationship(
                    source_id=src_id,
                    target_id=tgt_id,
                    relation=triplet.relation,
                    properties=props,
                )
                relationships.append(rel)
            except ValueError as exc:
                logger.warning("Skipping invalid relationship: %s", exc)

        return list(nodes.values()), relationships


# ---------------------------------------------------------------------------
# Deterministic infobox extraction (zero LLM cost)
# ---------------------------------------------------------------------------

_INFOBOX_FACTION_KEYS = ("affiliation", "affiliations", "crew", "organization", "team", "school")
_INFOBOX_ABILITY_KEYS = (
    "ability",
    "abilities",
    "devil fruit",
    "cursed technique",
    "techniques",
    "technique",
    "powers",
    "fighting style",
)


def extract_infobox_to_graph(
    article: ScrapedArticle,
    universe: Universe,
    alias_resolver: Optional[AliasResolver] = None,
) -> Tuple[List[BaseNode], List[Relationship]]:
    """
    Convert structured Fandom infobox fields into ontology-valid nodes and edges.

    Produces zero-LLM-cost ``CharacterNode`` (with aliases), ``FactionNode`` +
    ``MEMBER_OF`` edges, and ``AbilityNode`` + ``WIELDS`` edges.
    """
    if not article.title or not article.title.strip():
        return [], []
    if not article.infobox and not article.aliases:
        return [], []

    try:
        char_id = (
            alias_resolver.resolve(universe, article.title)
            if alias_resolver is not None
            else None
        ) or build_node_id(universe, article.title)
    except ValueError:
        return [], []

    char_props: Dict[str, Any] = {}
    if article.url:
        char_props["source_url"] = article.url

    nodes: List[BaseNode] = [
        CharacterNode(
            id=char_id,
            name=article.title.strip(),
            aliases=list(article.aliases),
            properties=char_props,
        )
    ]
    relationships: List[Relationship] = []
    seen_ids = {char_id}

    for key, values in article.infobox.items():
        if any(k in key for k in _INFOBOX_FACTION_KEYS):
            for val in values:
                try:
                    faction_id = (
                        alias_resolver.resolve(universe, val)
                        if alias_resolver is not None
                        else None
                    ) or build_node_id(universe, val)
                except ValueError:
                    continue
                if faction_id == char_id:
                    continue
                if faction_id not in seen_ids:
                    seen_ids.add(faction_id)
                    nodes.append(FactionNode(id=faction_id, name=val))
                props: Dict[str, Any] = {
                    "confidence": 0.95,
                    "evidence": f"Infobox ({key}): {article.title} — {val}",
                }
                if article.url:
                    props["source_url"] = article.url
                relationships.append(
                    Relationship(
                        source_id=char_id,
                        target_id=faction_id,
                        relation=RelationType.member_of,
                        properties=props,
                    )
                )
        elif any(k in key for k in _INFOBOX_ABILITY_KEYS):
            for val in values:
                try:
                    ability_id = (
                        alias_resolver.resolve(universe, val)
                        if alias_resolver is not None
                        else None
                    ) or build_node_id(universe, val)
                except ValueError:
                    continue
                if ability_id == char_id:
                    continue
                if ability_id not in seen_ids:
                    seen_ids.add(ability_id)
                    nodes.append(AbilityNode(id=ability_id, name=val))
                props = {
                    "confidence": 0.95,
                    "evidence": f"Infobox ({key}): {article.title} — {val}",
                }
                if article.url:
                    props["source_url"] = article.url
                relationships.append(
                    Relationship(
                        source_id=char_id,
                        target_id=ability_id,
                        relation=RelationType.wields,
                        properties=props,
                    )
                )

    return nodes, relationships


# ---------------------------------------------------------------------------
# Free offline heuristic extractor (zero API keys, zero network)
# ---------------------------------------------------------------------------

_NAME = r"([A-Z][A-Za-z0-9'.-]*(?:\s+[A-Z][A-Za-z0-9'.-]*){0,4})"

_HEURISTIC_PATTERNS: Tuple[Tuple[re.Pattern[str], NodeType, RelationType, NodeType, float], ...] = (
    # Character MEMBER_OF Faction
    (
        re.compile(
            rf"{_NAME}\s+is\s+(?:the\s+|a\s+|an\s+)?(?:captain|member|leader|commander|swordsman|navigator|chef|doctor|hero|student|teacher|sorcerer|founder|executive|vice-captain|first\s+mate)"
            rf"(?:\s+(?:of|in))?\s+(?:the\s+)?{_NAME}"
        ),
        NodeType.character,
        RelationType.member_of,
        NodeType.faction,
        0.85,
    ),
    (
        re.compile(rf"{_NAME}\s+(?:joined|leads|belongs\s+to|serves\s+in)\s+(?:the\s+)?{_NAME}"),
        NodeType.character,
        RelationType.member_of,
        NodeType.faction,
        0.80,
    ),
    # Character ALLIED_WITH Character
    (
        re.compile(rf"{_NAME}\s+(?:allied\s+with|is\s+allied\s+with|teamed\s+up\s+with)\s+(?:the\s+)?{_NAME}"),
        NodeType.character,
        RelationType.allied_with,
        NodeType.character,
        0.85,
    ),
    # Character FOUGHT Character
    (
        re.compile(rf"{_NAME}\s+(?:fought|defeated|battled|clashed\s+with|confronted)\s+(?:the\s+)?{_NAME}"),
        NodeType.character,
        RelationType.fought,
        NodeType.character,
        0.85,
    ),
    # Character WIELDS Ability
    (
        re.compile(rf"{_NAME}\s+(?:wields|uses|masters|possesses|ate|commands)\s+(?:the\s+)?{_NAME}"),
        NodeType.character,
        RelationType.wields,
        NodeType.ability,
        0.80,
    ),
    # Character PARTICIPATED_IN Event
    (
        re.compile(rf"{_NAME}\s+(?:participated\s+in|fought\s+in|survived)\s+(?:the\s+)?{_NAME}"),
        NodeType.character,
        RelationType.participated_in,
        NodeType.event,
        0.85,
    ),
    # Event OCCURRED_AT Location
    (
        re.compile(rf"(?:The\s+)?{_NAME}\s+(?:occurred\s+at|took\s+place\s+in|took\s+place\s+at|happened\s+at|happened\s+in)\s+(?:the\s+)?{_NAME}"),
        NodeType.event,
        RelationType.occurred_at,
        NodeType.location,
        0.85,
    ),
)

_TRAILING_NOISE = {"who", "which", "that", "and", "but", "when", "where", "while", "with", "for"}


def _clean_entity(raw: str) -> str:
    cleaned = re.sub(r"\s+", " ", raw).strip(" .,;:!?\"'")
    words = cleaned.split()
    while words and words[-1].lower() in _TRAILING_NOISE:
        words.pop()
    return " ".join(words)


class HeuristicExtractor(KnowledgeExtractor):
    """
    Zero-LLM offline regex extractor supporting all 6 ontology relations.

    Ideal for quick local demos, CI, tests, and environments without an LLM
    server or API key running.
    """

    DEFAULT_MODEL = "heuristic-regex-v1"

    def __init__(self, min_confidence: float = 0.5) -> None:
        self.llm_config = LLMConfig(provider=LLMProvider.custom, model=self.DEFAULT_MODEL)
        self.model = self.DEFAULT_MODEL
        self.min_confidence = min_confidence
        self._client = None

    def extract(self, text: str, universe: Universe) -> ExtractionResult:
        """Extract ontology-valid triplets from *text* using regex patterns."""
        sentences = [
            s.strip()
            for s in re.split(r"(?<!\b[A-Z]\.)(?<=[.!?])\s+|\n+", text)
            if s.strip()
        ]
        triplets: List[ExtractedTriplet] = []

        for sentence in sentences:
            for pattern, src_type, relation, tgt_type, confidence in _HEURISTIC_PATTERNS:
                if confidence < self.min_confidence:
                    continue
                for match in pattern.finditer(sentence):
                    subj = _clean_entity(match.group(1))
                    obj = _clean_entity(match.group(2))
                    if not subj or not obj or subj.lower() == obj.lower():
                        continue
                    try:
                        triplets.append(
                            ExtractedTriplet(
                                subject_name=subj,
                                subject_type=src_type,
                                relation=relation,
                                object_name=obj,
                                object_type=tgt_type,
                                confidence=confidence,
                                evidence=sentence,
                            )
                        )
                    except ValidationError:
                        continue

        return ExtractionResult(
            universe=universe,
            source_text=text,
            triplets=_dedupe_triplets(triplets),
        )
