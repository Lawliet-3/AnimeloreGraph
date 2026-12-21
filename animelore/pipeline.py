"""
AnimeloreGraph pipeline orchestrator.

Wires together multi-provider extraction (free/local Ollama, Gemini, Groq,
OpenRouter, HuggingFace, OpenAI, or zero-LLM HeuristicExtractor), infobox and
chunked sitemap scraping, smart graph storage, alias resolution, embeddings,
persistence (graph + aliases + ingested URLs + vectors), and GraphRAG Q&A.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Set

from .embeddings import InMemoryVectorStore, VectorStore, create_embedder
from .entity_resolution import AliasResolver
from .extractor import HeuristicExtractor, KnowledgeExtractor, extract_infobox_to_graph
from .graph_store import GraphStore
from .llm import LLMConfig, LLMProvider, resolve_llm_config
from .models import RelationType, Universe
from .query_engine import (
    AggregateResult,
    PathResult,
    QueryEngine,
    SemanticResult,
)
from .rag import AnswerResult, GraphRAGSynthesizer
from .scraper import SITEMAP_INDEX_URLS, FandomSitemapScraper, count_tokens

logger = logging.getLogger(__name__)


def _vectors_sidecar_path(graph_path: Path) -> Path:
    return graph_path.with_name(f"{graph_path.stem}.vectors.json")


class AnimeloreGraphPipeline:
    """
    End-to-end GraphRAG pipeline for multi-universe anime lore.
    """

    def __init__(
        self,
        graph_store: Optional[GraphStore] = None,
        vector_store: Optional[VectorStore] = None,
        extractor: Optional[KnowledgeExtractor] = None,
        embed_fn: Optional[Callable[[str], List[float]]] = None,
        openai_api_key: Optional[str] = None,
        alias_resolver: Optional[AliasResolver] = None,
        llm_config: Optional[LLMConfig] = None,
        provider: Optional[LLMProvider | str] = None,
        model: Optional[str] = None,
        synthesis_model: Optional[str] = None,
        base_url: Optional[str] = None,
        embed_backend: Optional[str] = None,
        synthesizer: Optional[GraphRAGSynthesizer] = None,
        offline_fallback: bool = False,
    ) -> None:
        self._graph = graph_store or GraphStore()
        self._vectors: VectorStore = vector_store or InMemoryVectorStore()

        resolved_config = llm_config or resolve_llm_config(
            provider=provider,
            model=model,
            base_url=base_url,
            openai_api_key=openai_api_key,
        )
        self._llm_config = resolved_config

        if extractor is not None:
            self._extractor: KnowledgeExtractor = extractor
        elif offline_fallback:
            self._extractor = HeuristicExtractor()
        else:
            self._extractor = KnowledgeExtractor(
                model=model,
                llm_config=resolved_config,
            )

        if embed_fn is None and embed_backend is not None:
            embed_fn = create_embedder(embed_backend)
        self._embed_fn = embed_fn

        self._alias_resolver = alias_resolver or AliasResolver()
        self._ingested_urls: Set[str] = set()
        self._query_engine = QueryEngine(
            graph_store=self._graph,
            vector_store=self._vectors,
            embed_fn=self._embed_fn,
        )

        if synthesizer is not None:
            self._synthesizer = synthesizer
        else:
            synth_config = (
                resolved_config.model_copy(update={"model": synthesis_model})
                if synthesis_model
                else resolved_config
            )
            self._synthesizer = GraphRAGSynthesizer(
                llm_config=None if offline_fallback else synth_config,
            )

    @classmethod
    def create_local(
        cls,
        graph_store: Optional[GraphStore] = None,
        vector_store: Optional[VectorStore] = None,
        embed_dim: int = 512,
        min_confidence: float = 0.5,
    ) -> "AnimeloreGraphPipeline":
        """
        Build a 100% free, zero-API-key, offline pipeline using
        ``HeuristicExtractor`` and ``LocalHashEmbedder``.
        """
        return cls(
            graph_store=graph_store,
            vector_store=vector_store,
            extractor=HeuristicExtractor(min_confidence=min_confidence),
            embed_fn=create_embedder("local", dim=embed_dim),
            offline_fallback=True,
        )

    # ------------------------------------------------------------------
    # Ingestion
    # ------------------------------------------------------------------

    def ingest(
        self,
        text: str,
        universe: Universe,
        auto_index: bool = False,
        chunk_max_tokens: Optional[int] = 1200,
        article_title: Optional[str] = None,
        source_url: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Extract knowledge from *text*, insert nodes and edges into the graph,
        and optionally (re-)index all touched nodes with rich graph context.
        """
        if chunk_max_tokens is not None and count_tokens(text) > chunk_max_tokens:
            result = self._extractor.extract_chunks(
                text,
                universe,
                max_tokens=chunk_max_tokens,
                article_title=article_title,
            )
        else:
            result = self._extractor.extract(text, universe)

        nodes, relationships = self._extractor.extraction_to_graph_objects(
            result,
            alias_resolver=self._alias_resolver,
            source_url=source_url,
        )

        nodes_added = 0
        touched_ids: Set[str] = set()
        for node in nodes:
            existed = self._graph.has_node(node.id)
            self._graph.add_node(node)
            self._alias_resolver.register_node(node)
            touched_ids.add(node.id)
            if not existed:
                nodes_added += 1

        edges_added = 0
        for rel in relationships:
            try:
                self._graph.add_edge(rel)
                edges_added += 1
                touched_ids.add(rel.source_id)
                touched_ids.add(rel.target_id)
            except (KeyError, ValueError) as exc:
                logger.warning("Skipped edge: %s", exc)

        # Re-index AFTER edges are inserted so embeddings capture full lore context.
        if auto_index and self._embed_fn is not None:
            for nid in touched_ids:
                if self._graph.has_node(nid):
                    self._query_engine.index_node(nid)

        logger.info(
            "[%s] Ingested passage: +%d nodes, +%d edges",
            universe.value,
            nodes_added,
            edges_added,
        )
        return {"nodes_added": nodes_added, "edges_added": edges_added}

    def ingest_batch(
        self,
        passages: List[Dict[str, Any]],
        auto_index: bool = False,
    ) -> List[Dict[str, Any]]:
        """Ingest a batch of ``{'text': ..., 'universe': Universe}`` dicts."""
        summaries = []
        for item in passages:
            universe = item["universe"]
            if isinstance(universe, str):
                universe = Universe(universe)
            summary = self.ingest(
                text=item["text"],
                universe=universe,
                auto_index=item.get("auto_index", auto_index),
                source_url=item.get("source_url"),
                article_title=item.get("article_title"),
            )
            summaries.append(summary)
        return summaries

    def register_alias(self, node_id: str, alias: str) -> None:
        """
        Register a manual alias for an existing node ID and persist it on the node.
        """
        if not self._graph.has_node(node_id):
            raise ValueError(f"Cannot register alias; node '{node_id}' not found.")
        universe = Universe(node_id.split("::")[0])
        self._alias_resolver.register(universe, alias, node_id)
        self._graph.add_node_alias(node_id, alias)

    def ingest_from_sitemap(
        self,
        universe: Universe,
        index_url: Optional[str] = None,
        auto_index: bool = False,
        max_pages: Optional[int] = None,
        scraper: Optional[FandomSitemapScraper] = None,
        checkpoint_path: Optional[str | Path] = None,
        checkpoint_every: int = 5,
        chunk_max_tokens: int = 1200,
        use_infobox: bool = True,
    ) -> List[Dict[str, Any]]:
        """
        Discover and ingest wiki pages from a Fandom sitemap index.

        Supports deterministic infobox parsing, section-aware Markdown chunking,
        per-page error resilience, URL deduplication, and incremental checkpoints.
        """
        scraper = scraper or FandomSitemapScraper()
        sitemap_url = index_url or SITEMAP_INDEX_URLS[universe]
        urls = scraper.discover_article_urls(sitemap_url)
        if max_pages is not None:
            urls = urls[:max_pages]

        summaries: List[Dict[str, Any]] = []
        processed_since_ckpt = 0

        for url in urls:
            if url in self._ingested_urls:
                continue
            article = scraper.fetch_article(url)
            if article is None or (not article.markdown and not article.infobox):
                continue

            nodes_added = 0
            edges_added = 0
            touched_ids: Set[str] = set()

            try:
                if use_infobox and (article.infobox or article.aliases):
                    ib_nodes, ib_rels = extract_infobox_to_graph(
                        article, universe, alias_resolver=self._alias_resolver
                    )
                    for node in ib_nodes:
                        existed = self._graph.has_node(node.id)
                        self._graph.add_node(node)
                        self._alias_resolver.register_node(node)
                        touched_ids.add(node.id)
                        if not existed:
                            nodes_added += 1
                    for rel in ib_rels:
                        try:
                            self._graph.add_edge(rel)
                            edges_added += 1
                            touched_ids.add(rel.source_id)
                            touched_ids.add(rel.target_id)
                        except (KeyError, ValueError) as exc:
                            logger.warning("Skipped infobox edge on %s: %s", url, exc)

                if article.markdown:
                    body_summary = self.ingest(
                        text=article.markdown,
                        universe=universe,
                        auto_index=auto_index,
                        chunk_max_tokens=chunk_max_tokens,
                        article_title=article.title or None,
                        source_url=url,
                    )
                    nodes_added += body_summary["nodes_added"]
                    edges_added += body_summary["edges_added"]

                if auto_index and self._embed_fn is not None:
                    for nid in touched_ids:
                        if self._graph.has_node(nid):
                            self._query_engine.index_node(nid)

                self._ingested_urls.add(url)
                summaries.append(
                    {
                        "url": url,
                        "nodes_added": nodes_added,
                        "edges_added": edges_added,
                    }
                )
                processed_since_ckpt += 1
            except Exception as exc:
                logger.warning("Failed to ingest article %s: %s", url, exc)
                continue

            if checkpoint_path and processed_since_ckpt >= checkpoint_every:
                self.save(str(checkpoint_path))
                processed_since_ckpt = 0

        if checkpoint_path and processed_since_ckpt > 0:
            self.save(str(checkpoint_path))

        return summaries

    # ------------------------------------------------------------------
    # Querying & GraphRAG synthesis
    # ------------------------------------------------------------------

    def query_paths(
        self,
        source_id: str,
        target_id: str,
        max_hops: int = 4,
        relation_filter: Optional[List[RelationType]] = None,
        undirected: bool = False,
    ) -> List[PathResult]:
        """Find multi-hop paths between two nodes."""
        return self._query_engine.find_paths(
            source_id,
            target_id,
            max_hops=max_hops,
            relation_filter=relation_filter,
            undirected=undirected,
        )

    def query_semantic(
        self,
        query_text: str,
        top_k: int = 10,
        universe: Optional[Universe] = None,
    ) -> List[SemanticResult]:
        """Semantic search across node descriptions and graph context."""
        return self._query_engine.semantic_search(
            query_text, top_k=top_k, universe=universe
        )

    def query_aggregate(
        self,
        universe: Optional[Universe] = None,
    ) -> List[AggregateResult]:
        """Return aggregate node/edge counts per universe."""
        return self._query_engine.aggregate_stats(universe=universe)

    def character_connections(
        self,
        character_id: str,
        depth: int = 2,
        direction: str = "both",
    ) -> Dict[str, Any]:
        """Return the BFS neighbourhood subgraph for a character."""
        return self._query_engine.get_character_connections(
            character_id, depth=depth, direction=direction
        )

    def reindex_all(self, universe: Optional[Universe] = None) -> int:
        """Re-embed all nodes using rich graph context text."""
        return self._query_engine.index_graph(universe=universe)

    def ask(
        self,
        question: str,
        universe: Optional[Universe] = None,
        top_k: int = 5,
        hops: int = 2,
        use_llm: bool = True,
    ) -> AnswerResult:
        """Answer a natural-language question using hybrid GraphRAG retrieval + synthesis."""
        return self._synthesizer.answer(
            question=question,
            query_engine=self._query_engine,
            universe=universe,
            top_k=top_k,
            hops=hops,
            alias_resolver=self._alias_resolver,
            use_llm=use_llm,
        )

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self, path: str | Path, save_vectors: bool = True) -> None:
        """
        Persist graph, aliases, and ingested URLs to *path* (and in-memory
        vectors to a sidecar ``<stem>.vectors.json`` when present).
        """
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = self._graph.to_dict()
        payload["aliases"] = self._alias_resolver.to_dict()
        payload["ingested_urls"] = sorted(self._ingested_urls)
        with target.open("w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2, ensure_ascii=False)
        logger.info("Pipeline saved to %s", target)

        if save_vectors and isinstance(self._vectors, InMemoryVectorStore) and len(self._vectors) > 0:
            self._vectors.save(_vectors_sidecar_path(target))

    @classmethod
    def load(
        cls,
        path: str | Path,
        embed_fn: Optional[Callable[[str], List[float]]] = None,
        openai_api_key: Optional[str] = None,
        vector_store: Optional[VectorStore] = None,
        extractor: Optional[KnowledgeExtractor] = None,
        llm_config: Optional[LLMConfig] = None,
        provider: Optional[LLMProvider | str] = None,
        embed_backend: Optional[str] = None,
        offline_fallback: bool = False,
    ) -> "AnimeloreGraphPipeline":
        """
        Load a previously saved pipeline from *path*, restoring graph nodes/edges,
        node + manual aliases, ingested URLs, and sidecar vector embeddings.
        """
        target = Path(path)
        graph = GraphStore.load(target)
        with target.open("r", encoding="utf-8") as fh:
            raw = json.load(fh)

        resolver = AliasResolver.from_dict(raw.get("aliases") or {})
        resolver.register_from_graph(graph)

        resolved_vectors = vector_store
        if resolved_vectors is None:
            sidecar = _vectors_sidecar_path(target)
            if sidecar.exists():
                resolved_vectors = InMemoryVectorStore.load(sidecar)

        pipeline = cls(
            graph_store=graph,
            vector_store=resolved_vectors,
            extractor=extractor,
            embed_fn=embed_fn,
            openai_api_key=openai_api_key,
            alias_resolver=resolver,
            llm_config=llm_config,
            provider=provider,
            embed_backend=embed_backend,
            offline_fallback=offline_fallback,
        )
        pipeline._ingested_urls = set(raw.get("ingested_urls") or [])
        logger.info("Pipeline loaded from %s", target)
        return pipeline

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def graph(self) -> GraphStore:
        """Access to the underlying ``GraphStore``."""
        return self._graph

    @property
    def alias_resolver(self) -> AliasResolver:
        """Access to the alias resolver used for entity resolution."""
        return self._alias_resolver

    @property
    def query_engine(self) -> QueryEngine:
        """Access to the underlying ``QueryEngine``."""
        return self._query_engine

    @property
    def ingested_urls(self) -> Set[str]:
        """Set of article URLs already ingested via ``ingest_from_sitemap``."""
        return set(self._ingested_urls)

    def stats(self) -> Dict[str, Any]:
        """Return high-level stats about the pipeline's knowledge graph."""
        return {
            "total_nodes": self._graph.node_count,
            "total_edges": self._graph.edge_count,
            "universe_breakdown": self._graph.universe_stats(),
        }
