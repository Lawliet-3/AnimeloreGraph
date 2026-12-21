"""
Query engine for multi-hop graph traversal, semantic search, and hybrid GraphRAG retrieval.

Combines graph-structural queries (directed/undirected BFS/DFS path-finding in
``GraphStore``) with alias mention matching and vector-based semantic lookup
(``VectorStore``) to answer complex, multi-hop questions across anime universe
knowledge graphs.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

from .embeddings import VectorStore
from .entity_resolution import AliasResolver
from .graph_store import GraphStore
from .models import RelationType, Universe

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Result dataclasses
# ---------------------------------------------------------------------------

@dataclass
class PathResult:
    """A single multi-hop path between two nodes."""

    source_id: str
    target_id: str
    path: List[str]
    hops: int = field(init=False)
    edges: List[Dict[str, Any]] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.hops = len(self.path) - 1


@dataclass
class SemanticResult:
    """A single semantic search hit."""

    node_id: str
    score: float
    node_data: Optional[Dict[str, Any]] = None


@dataclass
class AggregateResult:
    """Universe-level aggregate statistics."""

    universe: str
    total_nodes: int
    total_edges: int
    node_type_counts: Dict[str, int]
    relation_type_counts: Dict[str, int]


@dataclass
class RetrievalContext:
    """Structured subgraph context retrieved for grounded GraphRAG synthesis."""

    query: str
    universe: Optional[str]
    seed_nodes: List[str] = field(default_factory=list)
    nodes: List[Dict[str, Any]] = field(default_factory=list)
    edges: List[Dict[str, Any]] = field(default_factory=list)
    connecting_paths: List[PathResult] = field(default_factory=list)
    aggregate_summary: Optional[str] = None

    def format_context(self, max_nodes: int = 25, max_edges: int = 40) -> str:
        """Render the retrieved graph context into a grounded prompt block."""
        lines: List[str] = []
        if self.universe:
            lines.append(f"Universe scope: {self.universe}")
        if self.aggregate_summary:
            lines.append("Aggregate Statistics:")
            lines.append(self.aggregate_summary)
        if self.seed_nodes:
            lines.append("Seed Entities: " + ", ".join(self.seed_nodes))
        if self.nodes:
            lines.append("Entities:")
            for node in self.nodes[:max_nodes]:
                name = node.get("name", node.get("id"))
                nid = node.get("id", "")
                ntype = node.get("node_type", "Entity")
                extras: List[str] = []
                if node.get("aliases"):
                    extras.append("aliases: " + ", ".join(node["aliases"]))
                if node.get("description"):
                    extras.append(str(node["description"]))
                suffix = f" — {'; '.join(extras)}" if extras else ""
                lines.append(f"- [{nid}] {name} ({ntype}){suffix}")
        if self.connecting_paths:
            lines.append("Connecting Paths:")
            for p in self.connecting_paths[:10]:
                lines.append(f"- {' -> '.join(p.path)} ({p.hops} hops)")
        if self.edges:
            lines.append("Relationships:")
            for edge in self.edges[:max_edges]:
                src = edge.get("source_id", "")
                rel = edge.get("relation", "")
                tgt = edge.get("target_id", "")
                ev = (edge.get("properties") or {}).get("evidence")
                ev_str = f' | evidence: "{ev}"' if ev else ""
                lines.append(f"- {src} -[{rel}]-> {tgt}{ev_str}")
        if not lines:
            return "No matching graph context found."
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Query engine
# ---------------------------------------------------------------------------

class QueryEngine:
    """
    High-level query interface combining graph traversal and semantic search.
    """

    def __init__(
        self,
        graph_store: GraphStore,
        vector_store: Optional[VectorStore] = None,
        embed_fn: Optional[Callable[[str], List[float]]] = None,
    ) -> None:
        self._graph = graph_store
        self._vector = vector_store
        self._embed = embed_fn

    # ------------------------------------------------------------------
    # Multi-hop traversal queries
    # ------------------------------------------------------------------

    def find_paths(
        self,
        source_id: str,
        target_id: str,
        max_hops: int = 4,
        relation_filter: Optional[List[RelationType]] = None,
        undirected: bool = False,
    ) -> List[PathResult]:
        """
        Find all simple paths between *source_id* and *target_id*.

        When *undirected* is ``True``, edges are traversed in either direction.
        Cross-universe paths are never returned because the graph does not
        store cross-universe edges.
        """
        raw_paths = self._graph.multi_hop_paths(
            source_id,
            target_id,
            max_hops=max_hops,
            relation_filter=relation_filter,
            undirected=undirected,
        )
        results: List[PathResult] = []
        for path in raw_paths:
            edges = self._path_edges(
                path,
                relation_filter=relation_filter,
                undirected=undirected,
            )
            results.append(
                PathResult(source_id=source_id, target_id=target_id, path=path, edges=edges)
            )
        results.sort(key=lambda r: r.hops)
        return results

    def _path_edges(
        self,
        path: List[str],
        relation_filter: Optional[List[RelationType]] = None,
        undirected: bool = False,
    ) -> List[Dict[str, Any]]:
        """Return edge attribute dicts for each step in *path*, respecting filters."""
        allowed = {r.value for r in relation_filter} if relation_filter is not None else None
        edges: List[Dict[str, Any]] = []
        for i in range(len(path) - 1):
            u, v = path[i], path[i + 1]
            step_edges = self._graph.get_edges(source_id=u, target_id=v)
            if undirected and not step_edges:
                step_edges = self._graph.get_edges(source_id=v, target_id=u)
            elif undirected:
                # Include reverse matching edges only if they satisfy the filter too.
                reverse_edges = self._graph.get_edges(source_id=v, target_id=u)
                step_edges = step_edges + reverse_edges
            if allowed is not None:
                step_edges = [e for e in step_edges if e.get("relation") in allowed]
            edges.extend(step_edges)
        return edges

    def get_character_connections(
        self,
        character_id: str,
        depth: int = 2,
        direction: str = "both",
    ) -> Dict[str, Any]:
        """
        Return a subgraph centred on *character_id* up to *depth* hops.

        The universe is inferred from the character's ID prefix, ensuring
        the returned subgraph never spans multiple universes.
        """
        universe_str = character_id.split("::")[0]
        try:
            universe = Universe(universe_str)
        except ValueError:
            raise ValueError(
                f"Cannot infer universe from node ID '{character_id}'."
            )
        sub = self._graph.bfs_subgraph(
            character_id, max_depth=depth, universe=universe, direction=direction
        )
        return sub.to_dict()

    def find_shared_events(
        self,
        char_a: str,
        char_b: str,
    ) -> List[str]:
        """Return event node IDs that both *char_a* and *char_b* participated in."""
        a_events = {
            nid
            for nid in self._graph.neighbors(
                char_a, relation=RelationType.participated_in, direction="out"
            )
        }
        b_events = {
            nid
            for nid in self._graph.neighbors(
                char_b, relation=RelationType.participated_in, direction="out"
            )
        }
        return sorted(a_events & b_events)

    def find_characters_in_faction(self, faction_id: str) -> List[str]:
        """Return all character IDs that are members of *faction_id*."""
        return self._graph.neighbors(
            faction_id,
            relation=RelationType.member_of,
            direction="in",
        )

    def find_abilities_of_character(self, character_id: str) -> List[str]:
        """Return the ability node IDs wielded by *character_id*."""
        return self._graph.neighbors(
            character_id,
            relation=RelationType.wields,
            direction="out",
        )

    # ------------------------------------------------------------------
    # Semantic search & indexing
    # ------------------------------------------------------------------

    def semantic_search(
        self,
        query_text: str,
        top_k: int = 10,
        universe: Optional[Universe] = None,
    ) -> List[SemanticResult]:
        """Find nodes semantically similar to *query_text*."""
        if self._vector is None or self._embed is None:
            raise RuntimeError(
                "semantic_search requires a VectorStore and embed_fn. "
                "Provide these when constructing QueryEngine."
            )
        query_vector = self._embed(query_text)
        universe_filter = universe.value if universe else None
        hits = self._vector.query(
            query_vector, top_k=top_k, universe_filter=universe_filter
        )
        results = []
        for node_id, score in hits:
            node_data = self._graph.get_node(node_id)
            results.append(SemanticResult(node_id=node_id, score=score, node_data=node_data))
        return results

    def index_node(self, node_id: str, text: Optional[str] = None) -> None:
        """
        Embed *text* (or rich graph context for *node_id*) and upsert into VectorStore.
        """
        if self._vector is None or self._embed is None:
            raise RuntimeError("index_node requires a VectorStore and embed_fn.")
        embed_text = text if text is not None else self._graph.get_node_context_text(node_id)
        if not embed_text:
            embed_text = node_id
        vector = self._embed(embed_text)
        metadata = self._graph.get_node(node_id) or {}
        self._vector.upsert(node_id, vector, metadata=metadata)

    def index_graph(self, universe: Optional[Universe] = None) -> int:
        """Embed and index every node (optionally scoped to *universe*) using rich context."""
        if self._vector is None or self._embed is None:
            raise RuntimeError("index_graph requires a VectorStore and embed_fn.")
        node_ids = self._graph.iter_node_ids(universe=universe)
        for nid in node_ids:
            self.index_node(nid)
        return len(node_ids)

    # ------------------------------------------------------------------
    # Hybrid GraphRAG retrieval
    # ------------------------------------------------------------------

    def hybrid_retrieve(
        self,
        query_text: str,
        universe: Optional[Universe] = None,
        top_k: int = 5,
        hops: int = 2,
        alias_resolver: Optional[AliasResolver] = None,
    ) -> RetrievalContext:
        """
        Retrieve seed entities, multi-hop neighborhood, and connecting paths.

        Combines alias/name mention detection with semantic search (when a
        vector store + embedder are configured) and expands a bidirectional
        subgraph around the matched seeds.
        """
        target_universes = [universe] if universe is not None else list(Universe)
        resolver = alias_resolver
        if resolver is None:
            resolver = AliasResolver()
            resolver.register_from_graph(self._graph)

        seed_nodes: List[str] = []
        seen_seeds: set[str] = set()

        # 1. Exact/alias mention detection within allowed universe(s)
        for u in target_universes:
            for nid in resolver.find_mentions(u, query_text):
                if nid not in seen_seeds and self._graph.has_node(nid):
                    seen_seeds.add(nid)
                    seed_nodes.append(nid)
                    if len(seed_nodes) >= top_k:
                        break
            if len(seed_nodes) >= top_k:
                break

        # 2. Semantic search fallback/augmentation
        if self._vector is not None and self._embed is not None and len(seed_nodes) < top_k:
            sem_hits = self.semantic_search(
                query_text, top_k=top_k, universe=universe
            )
            for hit in sem_hits:
                if hit.score <= 0.0 and seed_nodes:
                    continue
                if hit.node_id not in seen_seeds and self._graph.has_node(hit.node_id):
                    seen_seeds.add(hit.node_id)
                    seed_nodes.append(hit.node_id)
                if len(seed_nodes) >= top_k:
                    break

        # 3. Expand bidirectional k-hop subgraph around seed nodes (universe-scoped)
        nodes_by_id: Dict[str, Dict[str, Any]] = {}
        edges_by_key: Dict[Tuple[str, str, str], Dict[str, Any]] = {}
        for seed in seed_nodes:
            seed_universe = Universe(seed.split("::", 1)[0])
            sub = self._graph.bfs_subgraph(
                seed, max_depth=hops, universe=seed_universe, direction="both"
            )
            sub_dict = sub.to_dict()
            for node in sub_dict["nodes"]:
                nodes_by_id[node["id"]] = node
            for edge in sub_dict["edges"]:
                ekey = (edge["source_id"], edge["target_id"], edge["relation"])
                edges_by_key[ekey] = edge

        # 4. Find connecting undirected paths between seed pairs in the same universe
        connecting_paths: List[PathResult] = []
        for i in range(len(seed_nodes)):
            for j in range(i + 1, len(seed_nodes)):
                a, b = seed_nodes[i], seed_nodes[j]
                if a.split("::", 1)[0] != b.split("::", 1)[0]:
                    continue
                paths = self.find_paths(a, b, max_hops=max(hops + 1, 3), undirected=True)
                if paths:
                    connecting_paths.append(paths[0])

        return RetrievalContext(
            query=query_text,
            universe=universe.value if universe else None,
            seed_nodes=seed_nodes,
            nodes=list(nodes_by_id.values()),
            edges=list(edges_by_key.values()),
            connecting_paths=connecting_paths,
        )

    # ------------------------------------------------------------------
    # Aggregate queries
    # ------------------------------------------------------------------

    def aggregate_stats(
        self,
        universe: Optional[Universe] = None,
    ) -> List[AggregateResult]:
        """Return aggregate counts per universe (or just for *universe* if given)."""
        universes = [universe] if universe else list(Universe)
        all_edges = self._graph.get_edges()
        results: List[AggregateResult] = []

        for u in universes:
            nodes = self._graph.nodes_by_universe(u)
            prefix = f"{u.value}::"

            node_type_counts: Dict[str, int] = {}
            for node in nodes:
                nt = node.get("node_type", "unknown")
                node_type_counts[nt] = node_type_counts.get(nt, 0) + 1

            rel_type_counts: Dict[str, int] = {}
            for edge in all_edges:
                if not (
                    edge.get("source_id", "").startswith(prefix)
                    and edge.get("target_id", "").startswith(prefix)
                ):
                    continue
                rt = edge.get("relation", "unknown")
                rel_type_counts[rt] = rel_type_counts.get(rt, 0) + 1

            results.append(
                AggregateResult(
                    universe=u.value,
                    total_nodes=len(nodes),
                    total_edges=sum(rel_type_counts.values()),
                    node_type_counts=node_type_counts,
                    relation_type_counts=rel_type_counts,
                )
            )
        return results

    def find_highly_connected_nodes(
        self,
        universe: Optional[Universe] = None,
        top_k: int = 10,
    ) -> List[Tuple[str, int]]:
        """Return the *top_k* nodes with the highest degree (in + out edges)."""
        return self._graph.node_degrees(universe=universe)[:top_k]
