"""
AnimeloreGraph — Multi-Universe Anime Lore GraphRAG System.

Public API surface:
- ``AnimeloreGraphPipeline``: end-to-end ingest, indexing, query, and GraphRAG orchestrator.
- ``GraphStore``: NetworkX-backed knowledge graph with strict ontology enforcement.
- ``QueryEngine``: directed/undirected multi-hop traversal, semantic search, and hybrid retrieval.
- ``KnowledgeExtractor`` / ``HeuristicExtractor``: LLM and zero-key offline extraction.
- ``GraphRAGSynthesizer`` / ``AnswerResult`` / ``Citation``: grounded Q&A synthesis.
- ``LLMProvider`` / ``LLMConfig`` / ``resolve_llm_config``: free/local & cloud provider config.
- ``VectorStore`` / ``InMemoryVectorStore`` / ``LocalHashEmbedder`` / ``create_embedder``.
- ``FandomSitemapScraper`` / ``extract_infobox`` / ``extract_article`` / ``chunk_markdown``.
- ``export_graph_html``: self-contained interactive HTML graph explorer.
- ``models.*``: Pydantic ontology definitions and validation helpers.
"""

from .embeddings import (
    InMemoryVectorStore,
    LocalHashEmbedder,
    OpenAICompatibleEmbedder,
    SentenceTransformerEmbedder,
    VectorStore,
    create_embedder,
    create_vector_store,
)
from .entity_resolution import AliasResolver
from .extractor import HeuristicExtractor, KnowledgeExtractor, extract_infobox_to_graph
from .graph_store import GraphStore
from .llm import (
    PROVIDER_PRESETS,
    LLMConfig,
    LLMProvider,
    build_instructor_client,
    build_openai_client,
    resolve_llm_config,
)
from .models import (
    ONTOLOGY_RULES,
    SYMMETRIC_RELATIONS,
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
    validate_ontology_edge,
)
from .pipeline import AnimeloreGraphPipeline
from .query_engine import (
    AggregateResult,
    PathResult,
    QueryEngine,
    RetrievalContext,
    SemanticResult,
)
from .rag import AnswerResult, Citation, GraphRAGSynthesizer
from .scraper import (
    SITEMAP_INDEX_URLS,
    FandomSitemapScraper,
    MarkdownChunk,
    ScrapedArticle,
    chunk_markdown,
    count_tokens,
    extract_article,
    extract_infobox,
)
from .visualizer import export_graph_html

__all__ = [
    # Pipeline
    "AnimeloreGraphPipeline",
    # Core components
    "GraphStore",
    "QueryEngine",
    "KnowledgeExtractor",
    "HeuristicExtractor",
    "extract_infobox_to_graph",
    "AliasResolver",
    # LLM configuration
    "LLMProvider",
    "LLMConfig",
    "PROVIDER_PRESETS",
    "resolve_llm_config",
    "build_openai_client",
    "build_instructor_client",
    # Embeddings & vector stores
    "VectorStore",
    "InMemoryVectorStore",
    "LocalHashEmbedder",
    "SentenceTransformerEmbedder",
    "OpenAICompatibleEmbedder",
    "create_embedder",
    "create_vector_store",
    # Models & ontology
    "Universe",
    "NodeType",
    "RelationType",
    "ONTOLOGY_RULES",
    "SYMMETRIC_RELATIONS",
    "validate_ontology_edge",
    "BaseNode",
    "CharacterNode",
    "FactionNode",
    "AbilityNode",
    "LocationNode",
    "EventNode",
    "Relationship",
    "ExtractedTriplet",
    "ExtractionResult",
    "build_node_id",
    # Scraper & chunking utilities
    "FandomSitemapScraper",
    "SITEMAP_INDEX_URLS",
    "ScrapedArticle",
    "MarkdownChunk",
    "extract_infobox",
    "extract_article",
    "chunk_markdown",
    "count_tokens",
    # Query & GraphRAG types
    "PathResult",
    "SemanticResult",
    "AggregateResult",
    "RetrievalContext",
    "Citation",
    "AnswerResult",
    "GraphRAGSynthesizer",
    # Visualization
    "export_graph_html",
]
