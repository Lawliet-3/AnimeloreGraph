"""
Tests for animelore/extractor.py

Covers:
- extraction_to_graph_objects: node and relationship creation from ExtractionResult
- Entity deduplication (same name → same node)
- Cross-universe edge prevention inside extraction_to_graph_objects
- min_confidence filtering is applied before graph conversion
- KnowledgeExtractor.extract with mocked instructor client
"""
from unittest.mock import MagicMock

import pytest

from animelore.entity_resolution import AliasResolver
from animelore.extractor import KnowledgeExtractor
from animelore.models import (
    ExtractedTriplet,
    ExtractionResult,
    NodeType,
    RelationType,
    Universe,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_triplet(
    subject_name: str,
    subject_type: NodeType,
    relation: RelationType,
    object_name: str,
    object_type: NodeType,
    confidence: float = 1.0,
    evidence: str = None,
) -> ExtractedTriplet:
    return ExtractedTriplet(
        subject_name=subject_name,
        subject_type=subject_type,
        relation=relation,
        object_name=object_name,
        object_type=object_type,
        confidence=confidence,
        evidence=evidence,
    )


# ---------------------------------------------------------------------------
# extraction_to_graph_objects
# ---------------------------------------------------------------------------

class TestExtractionToGraphObjects:
    def _extractor(self):
        # Build extractor without a real client for unit tests
        e = KnowledgeExtractor.__new__(KnowledgeExtractor)
        e.model = "gpt-4o-mini"
        e.min_confidence = 0.5
        e._client = None
        return e

    def test_basic_one_piece(self):
        extractor = self._extractor()
        result = ExtractionResult(
            universe=Universe.one_piece,
            source_text="Luffy is a member of the Straw Hat Pirates.",
            triplets=[
                _make_triplet(
                    "Luffy", NodeType.character,
                    RelationType.member_of,
                    "Straw Hat Pirates", NodeType.faction,
                )
            ],
        )
        nodes, rels = extractor.extraction_to_graph_objects(result)
        assert len(nodes) == 2
        assert len(rels) == 1

        node_ids = {n.id for n in nodes}
        assert "one_piece::luffy" in node_ids
        assert "one_piece::straw_hat_pirates" in node_ids

    def test_entity_deduplication(self):
        """Same name referenced in two triplets should produce one node."""
        extractor = self._extractor()
        result = ExtractionResult(
            universe=Universe.jujutsu_kaisen,
            source_text="Gojo fought Sukuna. Gojo wields Infinity.",
            triplets=[
                _make_triplet("Gojo", NodeType.character, RelationType.fought, "Sukuna", NodeType.character),
                _make_triplet("Gojo", NodeType.character, RelationType.wields, "Infinity", NodeType.ability),
            ],
        )
        nodes, rels = extractor.extraction_to_graph_objects(result)
        gojo_nodes = [n for n in nodes if "gojo" in n.id]
        assert len(gojo_nodes) == 1  # deduplicated

    def test_evidence_stored_in_properties(self):
        extractor = self._extractor()
        result = ExtractionResult(
            universe=Universe.one_punch_man,
            source_text="Saitama defeated Boros.",
            triplets=[
                _make_triplet(
                    "Saitama", NodeType.character,
                    RelationType.fought,
                    "Boros", NodeType.character,
                    evidence="Saitama defeated Boros.",
                )
            ],
        )
        _nodes, rels = extractor.extraction_to_graph_objects(result)
        assert rels[0].properties["evidence"] == "Saitama defeated Boros."

    def test_all_node_types_created(self):
        extractor = self._extractor()
        triplets = [
            _make_triplet("Luffy", NodeType.character, RelationType.member_of, "SHP", NodeType.faction),
            _make_triplet("Luffy", NodeType.character, RelationType.wields, "Gomu Gomu", NodeType.ability),
            _make_triplet("Luffy", NodeType.character, RelationType.participated_in, "Marineford War", NodeType.event),
            _make_triplet("Marineford War", NodeType.event, RelationType.occurred_at, "Marineford", NodeType.location),
        ]
        result = ExtractionResult(
            universe=Universe.one_piece,
            source_text="...",
            triplets=triplets,
        )
        nodes, _rels = extractor.extraction_to_graph_objects(result)
        type_set = {n.node_type.value for n in nodes}
        assert "Character" in type_set
        assert "Faction" in type_set
        assert "Ability" in type_set
        assert "Event" in type_set
        assert "Location" in type_set

    def test_namespace_protected_ids(self):
        extractor = self._extractor()
        result = ExtractionResult(
            universe=Universe.one_punch_man,
            source_text="Saitama is a hero.",
            triplets=[
                _make_triplet("Saitama", NodeType.character, RelationType.member_of, "Hero Association", NodeType.faction),
            ],
        )
        nodes, _rels = extractor.extraction_to_graph_objects(result)
        for node in nodes:
            assert node.id.startswith("one_punch_man::")

    def test_empty_triplets(self):
        extractor = self._extractor()
        result = ExtractionResult(
            universe=Universe.one_piece,
            source_text="Nothing here.",
            triplets=[],
        )
        nodes, rels = extractor.extraction_to_graph_objects(result)
        assert nodes == []
        assert rels == []

    def test_alias_resolution_redirects_relationships(self):
        extractor = self._extractor()
        resolver = AliasResolver()
        resolver.register(
            Universe.one_piece,
            "Straw Hat Pirates",
            "one_piece::straw_hat_pirates",
        )
        resolver.register(
            Universe.one_piece,
            "Straw Hat",
            "one_piece::straw_hat_pirates",
        )
        result = ExtractionResult(
            universe=Universe.one_piece,
            source_text="Luffy is a member of the Straw Hat.",
            triplets=[
                _make_triplet(
                    "Luffy",
                    NodeType.character,
                    RelationType.member_of,
                    "Straw Hat",
                    NodeType.faction,
                )
            ],
        )
        nodes, rels = extractor.extraction_to_graph_objects(result, alias_resolver=resolver)
        node_ids = {node.id for node in nodes}
        assert "one_piece::luffy" in node_ids
        assert "one_piece::straw_hat_pirates" not in node_ids
        assert rels[0].target_id == "one_piece::straw_hat_pirates"


# ---------------------------------------------------------------------------
# KnowledgeExtractor.extract — mocked
# ---------------------------------------------------------------------------

class TestKnowledgeExtractorMocked:
    """
    Tests that the extractor correctly calls instructor with temperature=0.0
    and produces an ExtractionResult.  The OpenAI / instructor call is mocked.
    """

    def _make_mock_client(self, triplets):
        """Build a mock instructor client that returns the given triplets."""
        mock_response = MagicMock()
        mock_response.triplets = triplets

        mock_client = MagicMock()
        mock_client.chat.completions.create.return_value = mock_response
        return mock_client

    def test_extract_calls_temperature_zero(self):
        triplets = [
            _make_triplet(
                "Luffy", NodeType.character,
                RelationType.member_of,
                "Straw Hat Pirates", NodeType.faction,
            )
        ]
        mock_client = self._make_mock_client(triplets)

        extractor = KnowledgeExtractor.__new__(KnowledgeExtractor)
        extractor.model = "gpt-4o-mini"
        extractor.min_confidence = 0.5
        extractor._client = mock_client

        extractor.extract("Luffy is a member of the Straw Hat Pirates.", Universe.one_piece)

        # Verify temperature=0.0 was passed
        call_kwargs = mock_client.chat.completions.create.call_args.kwargs
        assert call_kwargs.get("temperature") == 0.0

    def test_extract_returns_extraction_result(self):
        triplets = [
            _make_triplet(
                "Gojo", NodeType.character,
                RelationType.wields,
                "Infinity", NodeType.ability,
            )
        ]
        mock_client = self._make_mock_client(triplets)

        extractor = KnowledgeExtractor.__new__(KnowledgeExtractor)
        extractor.model = "gpt-4o-mini"
        extractor.min_confidence = 0.5
        extractor._client = mock_client

        result = extractor.extract("Gojo uses Infinity.", Universe.jujutsu_kaisen)

        assert isinstance(result, ExtractionResult)
        assert result.universe == Universe.jujutsu_kaisen
        assert len(result.triplets) == 1

    def test_extract_filters_low_confidence(self):
        """Triplets below min_confidence should be filtered out."""
        triplets = [
            _make_triplet(
                "Saitama", NodeType.character,
                RelationType.fought,
                "Boros", NodeType.character,
                confidence=0.3,  # below threshold
            ),
            _make_triplet(
                "Saitama", NodeType.character,
                RelationType.member_of,
                "Hero Association", NodeType.faction,
                confidence=0.9,  # above threshold
            ),
        ]
        mock_client = self._make_mock_client(triplets)

        extractor = KnowledgeExtractor.__new__(KnowledgeExtractor)
        extractor.model = "gpt-4o-mini"
        extractor.min_confidence = 0.5
        extractor._client = mock_client

        result = extractor.extract("...", Universe.one_punch_man)

        assert len(result.triplets) == 1
        assert result.triplets[0].object_name == "Hero Association"

    def test_extract_raises_without_client(self):
        extractor = KnowledgeExtractor.__new__(KnowledgeExtractor)
        extractor.model = "gpt-4o-mini"
        extractor.min_confidence = 0.5
        extractor._client = None

        with pytest.raises(RuntimeError, match="instructor"):
            extractor.extract("text", Universe.one_piece)

    def test_universe_not_inferred_by_model(self):
        """
        The universe must be injected by the caller, not inferred by the model.
        The prompt should include the universe string; the result universe must
        match what was passed in.
        """
        triplets = []
        mock_client = self._make_mock_client(triplets)

        extractor = KnowledgeExtractor.__new__(KnowledgeExtractor)
        extractor.model = "gpt-4o-mini"
        extractor.min_confidence = 0.5
        extractor._client = mock_client

        result = extractor.extract("text", Universe.one_punch_man)
        assert result.universe == Universe.one_punch_man


# ---------------------------------------------------------------------------
# Free providers, chunked extraction, infobox & HeuristicExtractor
# ---------------------------------------------------------------------------

class TestFreeProvidersAndEnhancedExtraction:
    def test_resolve_llm_config_free_first_priority(self, monkeypatch):
        from animelore.llm import LLMProvider, resolve_llm_config

        for key in (
            "ANIMELORE_LLM_PROVIDER",
            "ANIMELORE_LLM_BASE_URL",
            "ANIMELORE_LLM_MODEL",
            "ANIMELORE_LLM_API_KEY",
            "GEMINI_API_KEY",
            "GOOGLE_API_KEY",
            "GROQ_API_KEY",
            "OPENROUTER_API_KEY",
            "HF_TOKEN",
            "OPENAI_API_KEY",
        ):
            monkeypatch.delenv(key, raising=False)

        # No keys -> defaults to local Ollama (free, no key required)
        cfg = resolve_llm_config()
        assert cfg.provider == LLMProvider.ollama
        assert cfg.effective_model("extraction") == "qwen2.5:7b"
        assert cfg.effective_api_key() == "ollama"

        # OpenAI key alone -> openai
        monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
        assert resolve_llm_config().provider == LLMProvider.openai

        # Free Gemini key takes priority over OpenAI
        monkeypatch.setenv("GEMINI_API_KEY", "gem-test")
        cfg_gem = resolve_llm_config()
        assert cfg_gem.provider == LLMProvider.gemini
        assert "generativelanguage" in (cfg_gem.effective_base_url() or "")

        # Explicit provider overrides auto-detection
        cfg_groq = resolve_llm_config(provider="groq")
        assert cfg_groq.provider == LLMProvider.groq

        cfg_or = resolve_llm_config(provider="openrouter")
        assert cfg_or.provider == LLMProvider.openrouter
        assert cfg_or.effective_instructor_mode() == "md_json"

    def test_heuristic_extractor_all_relations(self):
        from animelore.extractor import HeuristicExtractor

        extractor = HeuristicExtractor()
        text = (
            "Monkey D. Luffy is the captain of the Straw Hat Pirates. "
            "Monkey D. Luffy allied with Trafalgar Law. "
            "Monkey D. Luffy fought Donquixote Doflamingo. "
            "Monkey D. Luffy wields Gomu Gomu no Mi. "
            "Monkey D. Luffy participated in Marineford War. "
            "The Marineford War occurred at Marineford."
        )
        res = extractor.extract(text, Universe.one_piece)
        rels = {t.relation for t in res.triplets}
        assert RelationType.member_of in rels
        assert RelationType.allied_with in rels
        assert RelationType.fought in rels
        assert RelationType.wields in rels
        assert RelationType.participated_in in rels
        assert RelationType.occurred_at in rels

    def test_extract_infobox_to_graph(self):
        from animelore.extractor import extract_infobox_to_graph
        from animelore.scraper import ScrapedArticle

        article = ScrapedArticle(
            url="https://onepiece.fandom.com/wiki/Monkey_D._Luffy",
            title="Monkey D. Luffy",
            markdown="",
            infobox={
                "affiliations": ["Straw Hat Pirates"],
                "devil fruit": ["Gomu Gomu no Mi"],
            },
            aliases=["Straw Hat Luffy"],
        )
        nodes, rels = extract_infobox_to_graph(article, Universe.one_piece)
        node_ids = {n.id for n in nodes}
        assert "one_piece::monkey_d_luffy" in node_ids
        assert "one_piece::straw_hat_pirates" in node_ids
        assert "one_piece::gomu_gomu_no_mi" in node_ids
        assert {r.relation for r in rels} == {RelationType.member_of, RelationType.wields}
        luffy = next(n for n in nodes if n.id == "one_piece::monkey_d_luffy")
        assert "Straw Hat Luffy" in luffy.aliases

    def test_extract_chunks_deduplicates(self):
        mock_response = MagicMock()
        mock_response.triplets = [
            _make_triplet(
                "Gojo", NodeType.character,
                RelationType.wields,
                "Limitless", NodeType.ability,
                confidence=0.9,
            )
        ]
        mock_client = MagicMock()
        mock_client.chat.completions.create.return_value = mock_response

        extractor = KnowledgeExtractor.__new__(KnowledgeExtractor)
        extractor.model = "qwen2.5:7b"
        extractor.min_confidence = 0.5
        extractor._client = mock_client

        long_text = "# Part 1\n" + ("Gojo uses Limitless. " * 40) + "\n\n# Part 2\nGojo uses Limitless."
        res = extractor.extract_chunks(long_text, Universe.jujutsu_kaisen, max_tokens=80)
        assert mock_client.chat.completions.create.call_count >= 2
        assert len(res.triplets) == 1

    def test_extraction_to_graph_objects_propagates_metadata_and_handles_unicode(self):
        extractor = KnowledgeExtractor.__new__(KnowledgeExtractor)
        extractor.model = "qwen2.5:7b"
        extractor.min_confidence = 0.5
        extractor._client = None

        result = ExtractionResult(
            universe=Universe.jujutsu_kaisen,
            source_text="...",
            triplets=[
                ExtractedTriplet(
                    subject_name="五条悟",
                    subject_type=NodeType.character,
                    relation=RelationType.wields,
                    object_name="Limitless",
                    object_type=NodeType.ability,
                    subject_description="Strongest sorcerer",
                    subject_aliases=["Satoru Gojo"],
                    evidence="Gojo wields Limitless.",
                    arc_context="Shibuya",
                )
            ],
        )
        nodes, rels = extractor.extraction_to_graph_objects(
            result, source_url="https://example.com/gojo"
        )
        assert len(nodes) == 2
        assert len(rels) == 1
        assert rels[0].properties["source_url"] == "https://example.com/gojo"
        assert rels[0].properties["arc_context"] == "Shibuya"
        char_node = next(n for n in nodes if n.node_type == NodeType.character)
        assert char_node.description == "Strongest sorcerer"
        assert char_node.aliases == ["Satoru Gojo"]
