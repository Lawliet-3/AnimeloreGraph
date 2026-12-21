"""
Graph storage layer for the AnimeloreGraph system.

Wraps a ``networkx.MultiDiGraph`` and provides:
- Typed node / edge insertion with namespace-protected IDs and ontology checks.
- Smart attribute merging on duplicate nodes and evidence accumulation on edges.
- Universe-scoped subgraph extraction for cross-contamination prevention.
- Directed and bidirectional/undirected multi-hop traversal helpers.
- JSON serialisation / deserialisation with full validation (no external DB required).
"""
from __future__ import annotations

import json
import logging
from collections import deque
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

import networkx as nx

from .models import (
    AbilityNode,
    BaseNode,
    CharacterNode,
    EventNode,
    FactionNode,
    LocationNode,
    NodeType,
    Relationship,
    RelationType,
    Universe,
    _validate_node_id,
    validate_ontology_edge,
)

logger = logging.getLogger(__name__)

# Map NodeType enum → concrete model class
_NODE_TYPE_MAP: Dict[NodeType, type[BaseNode]] = {
    NodeType.character: CharacterNode,
    NodeType.faction: FactionNode,
    NodeType.ability: AbilityNode,
    NodeType.location: LocationNode,
    NodeType.event: EventNode,
}


def _merge_unique_list(existing: Iterable[Any], incoming: Iterable[Any]) -> List[Any]:
    """Return order-preserving deduplicated union of two iterables."""
    merged: List[Any] = list(existing)
    seen = set()
    for item in merged:
        try:
            seen.add(item)
        except TypeError:
            pass
    for item in incoming:
        try:
            if item in seen:
                continue
            seen.add(item)
        except TypeError:
            if item in merged:
                continue
        merged.append(item)
    return merged


def _merge_properties(existing: Dict[str, Any], incoming: Dict[str, Any]) -> Dict[str, Any]:
    """Merge edge/node property dicts while accumulating lists and evidence."""
    merged = dict(existing)
    for k, v in incoming.items():
        if v is None:
            continue
        if k not in merged or merged[k] is None:
            merged[k] = list(v) if isinstance(v, list) else v
        elif isinstance(merged[k], list) and isinstance(v, list):
            merged[k] = _merge_unique_list(merged[k], v)
        elif k == "confidence" and isinstance(merged[k], (int, float)) and isinstance(v, (int, float)):
            merged[k] = max(merged[k], v)
    return merged


def _merge_edge_properties(existing: Dict[str, Any], incoming: Dict[str, Any]) -> Dict[str, Any]:
    """Merge relationship properties and accumulate unique evidence quotes & sources."""
    merged = _merge_properties(existing, incoming)

    # Accumulate all unique evidence strings in evidence_list while preserving
    # the first non-empty ``evidence`` string for backwards compatibility.
    ev_candidates: List[str] = []
    for src_dict in (existing, incoming):
        ev_list = src_dict.get("evidence_list")
        if isinstance(ev_list, list):
            ev_candidates.extend(str(e) for e in ev_list if e)
        ev_single = src_dict.get("evidence")
        if ev_single:
            ev_candidates.append(str(ev_single))
    if ev_candidates:
        unique_ev = _merge_unique_list([], ev_candidates)
        merged["evidence_list"] = unique_ev
        merged.setdefault("evidence", unique_ev[0])
        if not merged.get("evidence"):
            merged["evidence"] = unique_ev[0]

    # Accumulate source_url values into sources list if provided.
    src_candidates: List[str] = []
    for src_dict in (existing, incoming):
        s_list = src_dict.get("sources")
        if isinstance(s_list, list):
            src_candidates.extend(str(s) for s in s_list if s)
        s_single = src_dict.get("source_url")
        if s_single:
            src_candidates.append(str(s_single))
    if src_candidates:
        merged["sources"] = _merge_unique_list([], src_candidates)

    return merged


class GraphStore:
    """
    In-memory ``networkx.MultiDiGraph``-backed knowledge graph store.

    All node IDs follow the ``universe::name`` convention enforced by the
    ``BaseNode`` validator. Cross-universe edges are rejected at the
    ``Relationship`` model layer, and ontology domain/range rules are
    validated on every ``add_edge`` call.
    """

    def __init__(self) -> None:
        self._graph: nx.MultiDiGraph = nx.MultiDiGraph()

    # ------------------------------------------------------------------
    # Node operations
    # ------------------------------------------------------------------

    def add_node(self, node: BaseNode) -> None:
        """
        Insert or smartly merge a node.

        If a node with the same ``id`` already exists:
        - Non-empty scalar values (``name``, ``node_type``, ``description``)
          are preserved; missing/empty ``description`` is filled in.
        - ``aliases`` are merged via deduplicated union preserving order.
        - ``properties`` are merged (missing/None filled; lists unioned).
        """
        data = node.model_dump(mode="json")
        if self._graph.has_node(node.id):
            existing = self._graph.nodes[node.id]
            incoming_type = data.get("node_type")
            existing_type = existing.get("node_type")
            if incoming_type and existing_type and incoming_type != existing_type:
                logger.warning(
                    "Node '%s' type conflict on merge: keeping '%s', ignoring '%s'.",
                    node.id,
                    existing_type,
                    incoming_type,
                )

            # Fill missing/empty description without overwriting existing non-empty value.
            incoming_desc = data.get("description")
            if incoming_desc and not existing.get("description"):
                existing["description"] = incoming_desc

            # Merge aliases preserving order.
            existing_aliases = existing.get("aliases") or []
            incoming_aliases = data.get("aliases") or []
            existing["aliases"] = _merge_unique_list(existing_aliases, incoming_aliases)

            # Merge properties dicts.
            existing_props = existing.get("properties") or {}
            incoming_props = data.get("properties") or {}
            existing["properties"] = _merge_properties(existing_props, incoming_props)

            # Add any keys absent from existing.
            for k, v in data.items():
                if k not in existing:
                    existing[k] = v
            logger.debug("Merged node %s", node.id)
        else:
            self._graph.add_node(node.id, **data)
            logger.debug("Added node %s", node.id)

    def get_node(self, node_id: str) -> Optional[Dict[str, Any]]:
        """Return the attribute dict for a node, or ``None`` if absent."""
        _validate_node_id(node_id)
        if self._graph.has_node(node_id):
            return dict(self._graph.nodes[node_id])
        return None

    def has_node(self, node_id: str) -> bool:
        return self._graph.has_node(node_id)

    def add_node_alias(self, node_id: str, alias: str) -> bool:
        """
        Append *alias* to an existing node's ``aliases`` list if not present.

        Returns ``True`` if the node exists, ``False`` otherwise.
        """
        _validate_node_id(node_id)
        if not self._graph.has_node(node_id):
            return False
        node_data = self._graph.nodes[node_id]
        aliases = node_data.get("aliases") or []
        node_data["aliases"] = _merge_unique_list(aliases, [alias])
        return True

    def iter_node_ids(self, universe: Optional[Universe] = None) -> List[str]:
        """Return all node IDs, optionally scoped to *universe*."""
        prefix = f"{universe.value}::" if universe else None
        return [
            nid
            for nid in self._graph.nodes
            if prefix is None or nid.startswith(prefix)
        ]

    def nodes_by_universe(self, universe: Universe) -> List[Dict[str, Any]]:
        """Return all nodes belonging to *universe*."""
        prefix = f"{universe.value}::"
        return [
            dict(data)
            for nid, data in self._graph.nodes(data=True)
            if nid.startswith(prefix)
        ]

    def nodes_by_type(
        self,
        node_type: NodeType,
        universe: Optional[Universe] = None,
    ) -> List[Dict[str, Any]]:
        """Return nodes filtered by type (and optionally by universe)."""
        results = []
        prefix = f"{universe.value}::" if universe else None
        for nid, data in self._graph.nodes(data=True):
            if data.get("node_type") != node_type.value:
                continue
            if prefix and not nid.startswith(prefix):
                continue
            results.append(dict(data))
        return results

    def node_degrees(self, universe: Optional[Universe] = None) -> List[Tuple[str, int]]:
        """Return ``(node_id, total_degree)`` pairs sorted descending by degree."""
        prefix = f"{universe.value}::" if universe else None
        degrees: List[Tuple[str, int]] = []
        for nid in self._graph.nodes:
            if prefix and not nid.startswith(prefix):
                continue
            deg = int(self._graph.in_degree(nid) + self._graph.out_degree(nid))
            degrees.append((nid, deg))
        degrees.sort(key=lambda x: x[1], reverse=True)
        return degrees

    def get_node_context_text(self, node_id: str, max_edges: int = 12) -> str:
        """
        Build a rich textual description of *node_id* for embedding and RAG.

        Combines canonical name, node type, aliases, description, and up to
        *max_edges* incident relationships with verbatim evidence snippets.
        """
        _validate_node_id(node_id)
        if not self._graph.has_node(node_id):
            return ""
        data = self._graph.nodes[node_id]
        name = data.get("name", node_id)
        node_type = data.get("node_type", "Entity")
        parts: List[str] = [f"{name} ({node_type})"]

        aliases = data.get("aliases") or []
        if aliases:
            parts.append("Aliases: " + ", ".join(str(a) for a in aliases))

        desc = data.get("description")
        if desc:
            parts.append(str(desc))

        rel_lines: List[str] = []
        for u, v, key, edata in self._graph.out_edges(node_id, keys=True, data=True):
            tgt_name = self._graph.nodes[v].get("name", v) if self._graph.has_node(v) else v
            line = f"{name} {key} {tgt_name}"
            ev = edata.get("properties", {}).get("evidence")
            if ev:
                line += f" — {ev}"
            rel_lines.append(line)
            if len(rel_lines) >= max_edges:
                break

        if len(rel_lines) < max_edges:
            for u, v, key, edata in self._graph.in_edges(node_id, keys=True, data=True):
                src_name = self._graph.nodes[u].get("name", u) if self._graph.has_node(u) else u
                line = f"{src_name} {key} {name}"
                ev = edata.get("properties", {}).get("evidence")
                if ev:
                    line += f" — {ev}"
                rel_lines.append(line)
                if len(rel_lines) >= max_edges:
                    break

        if rel_lines:
            parts.append("Facts: " + "; ".join(rel_lines))

        return ". ".join(parts)

    # ------------------------------------------------------------------
    # Edge operations
    # ------------------------------------------------------------------

    def add_edge(self, relationship: Relationship) -> None:
        """
        Insert or merge a directed edge.

        Both endpoints must already exist and match the strict ontology
        ``(source_type, relation, target_type)`` rule. If the same
        ``(source_id, target_id, relation)`` edge already exists, its
        ``properties`` are merged so evidence quotes accumulate instead of
        being overwritten.
        """
        if not self._graph.has_node(relationship.source_id):
            raise KeyError(
                f"Source node '{relationship.source_id}' not found in graph. "
                "Add the node before adding an edge."
            )
        if not self._graph.has_node(relationship.target_id):
            raise KeyError(
                f"Target node '{relationship.target_id}' not found in graph. "
                "Add the node before adding an edge."
            )

        src_type = NodeType(self._graph.nodes[relationship.source_id]["node_type"])
        tgt_type = NodeType(self._graph.nodes[relationship.target_id]["node_type"])
        validate_ontology_edge(src_type, relationship.relation, tgt_type)

        edge_key = relationship.relation.value
        edge_data = relationship.model_dump(mode="json")
        incoming_props = dict(edge_data.get("properties") or {})

        if self._graph.has_edge(relationship.source_id, relationship.target_id, key=edge_key):
            existing = self._graph[relationship.source_id][relationship.target_id][edge_key]
            existing_props = dict(existing.get("properties") or {})
            existing["properties"] = _merge_edge_properties(existing_props, incoming_props)
            logger.debug(
                "Merged edge %s -[%s]-> %s",
                relationship.source_id,
                edge_key,
                relationship.target_id,
            )
            return

        edge_data["properties"] = _merge_edge_properties({}, incoming_props)
        self._graph.add_edge(
            relationship.source_id,
            relationship.target_id,
            key=edge_key,
            **edge_data,
        )
        logger.debug(
            "Added edge %s -[%s]-> %s",
            relationship.source_id,
            edge_key,
            relationship.target_id,
        )

    def get_edges(
        self,
        source_id: Optional[str] = None,
        target_id: Optional[str] = None,
        relation: Optional[RelationType] = None,
    ) -> List[Dict[str, Any]]:
        """
        Return edges matching the (optional) filter criteria.

        At least one of *source_id*, *target_id*, or *relation* should be
        provided for efficiency; passing none returns all edges.
        """
        results = []
        for u, v, key, data in self._graph.edges(data=True, keys=True):
            if source_id is not None and u != source_id:
                continue
            if target_id is not None and v != target_id:
                continue
            if relation is not None and key != relation.value:
                continue
            results.append({"source_id": u, "target_id": v, "relation": key, **data})
        return results

    # ------------------------------------------------------------------
    # Multi-hop traversal
    # ------------------------------------------------------------------

    def neighbors(
        self,
        node_id: str,
        relation: Optional[RelationType] = None,
        direction: str = "out",
    ) -> List[str]:
        """
        Return direct neighbours of *node_id*.

        Parameters
        ----------
        node_id:
            Starting node.
        relation:
            If provided, only traverse edges of this type.
        direction:
            ``'out'`` (successors), ``'in'`` (predecessors), or
            ``'both'``.
        """
        _validate_node_id(node_id)
        if direction not in {"out", "in", "both"}:
            raise ValueError(
                f"Invalid direction '{direction}'. Expected 'out', 'in', or 'both'."
            )
        if not self._graph.has_node(node_id):
            return []

        def _filtered(edges: Iterable[Tuple[str, str, str]]) -> List[str]:
            result = []
            for u, v, key in edges:
                if relation is None or key == relation.value:
                    result.append(v if u == node_id else u)
            return result

        if direction == "out":
            return _filtered(list(self._graph.out_edges(node_id, keys=True)))
        if direction == "in":
            return _filtered(list(self._graph.in_edges(node_id, keys=True)))
        out = _filtered(list(self._graph.out_edges(node_id, keys=True)))
        inc = _filtered(list(self._graph.in_edges(node_id, keys=True)))
        seen: Set[str] = set()
        combined = []
        for nid in out + inc:
            if nid not in seen:
                seen.add(nid)
                combined.append(nid)
        return combined

    def multi_hop_paths(
        self,
        source_id: str,
        target_id: str,
        max_hops: int = 4,
        relation_filter: Optional[List[RelationType]] = None,
        undirected: bool = False,
    ) -> List[List[str]]:
        """
        Return all simple paths from *source_id* to *target_id* up to
        *max_hops* edges.

        If *relation_filter* is given, only edges whose type is in the list
        are traversed. When *undirected* is ``True``, edges can be traversed
        in either direction (useful for shared-faction / shared-event paths
        and symmetric relations like ``ALLIED_WITH`` or ``FOUGHT``).
        """
        _validate_node_id(source_id)
        _validate_node_id(target_id)

        if not self._graph.has_node(source_id) or not self._graph.has_node(target_id):
            return []

        view: Any = self._graph
        if relation_filter is not None:
            allowed_keys = {r.value for r in relation_filter}
            view = nx.subgraph_view(
                view,
                filter_edge=lambda u, v, k: k in allowed_keys,
            )

        if undirected:
            view = view.to_undirected(as_view=True)

        try:
            paths = list(
                nx.all_simple_paths(view, source_id, target_id, cutoff=max_hops)
            )
        except (nx.NodeNotFound, nx.NetworkXError):
            paths = []
        return paths

    def bfs_subgraph(
        self,
        root_id: str,
        max_depth: int = 2,
        universe: Optional[Universe] = None,
        direction: str = "out",
    ) -> "GraphStore":
        """
        Return a new ``GraphStore`` containing the BFS neighbourhood of
        *root_id* up to *max_depth* hops.

        Parameters
        ----------
        root_id:
            Starting node ID. Returns an empty ``GraphStore`` if absent.
        max_depth:
            Maximum traversal depth from *root_id*.
        universe:
            If provided only nodes within that universe are included.
        direction:
            ``'out'`` (successors), ``'in'`` (predecessors), or ``'both'``.
        """
        _validate_node_id(root_id)
        if direction not in {"out", "in", "both"}:
            raise ValueError(
                f"Invalid direction '{direction}'. Expected 'out', 'in', or 'both'."
            )
        if not self._graph.has_node(root_id):
            return GraphStore()

        visited: Set[str] = set()
        queue: deque[Tuple[str, int]] = deque([(root_id, 0)])
        prefix = f"{universe.value}::" if universe else None

        while queue:
            current, depth = queue.popleft()
            if current in visited:
                continue
            if prefix and not current.startswith(prefix):
                continue
            visited.add(current)
            if depth < max_depth:
                if direction in {"out", "both"}:
                    for successor in self._graph.successors(current):
                        if successor not in visited:
                            queue.append((successor, depth + 1))
                if direction in {"in", "both"}:
                    for predecessor in self._graph.predecessors(current):
                        if predecessor not in visited:
                            queue.append((predecessor, depth + 1))

        sub = GraphStore()
        sub._graph = self._graph.subgraph(visited).copy()
        return sub

    # ------------------------------------------------------------------
    # Serialisation
    # ------------------------------------------------------------------

    def to_dict(self) -> Dict[str, Any]:
        """Serialise the entire graph to a JSON-compatible dictionary."""
        return {
            "nodes": [
                {"id": nid, **dict(data)}
                for nid, data in self._graph.nodes(data=True)
            ],
            "edges": [
                {"source_id": u, "target_id": v, "relation": k, **dict(data)}
                for u, v, k, data in self._graph.edges(data=True, keys=True)
            ],
        }

    def save(self, path: str | Path) -> None:
        """Persist the graph as a JSON file at *path*."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as fh:
            json.dump(self.to_dict(), fh, indent=2, ensure_ascii=False)
        logger.info("Graph saved to %s", path)

    @classmethod
    def load(cls, path: str | Path) -> "GraphStore":
        """Load and strictly validate a previously saved graph from *path*."""
        path = Path(path)
        with path.open("r", encoding="utf-8") as fh:
            data = json.load(fh)

        store = cls()
        for node_data in data.get("nodes", []):
            node_type_value = node_data.get("node_type")
            node_type = NodeType(node_type_value)
            node_cls = _NODE_TYPE_MAP.get(node_type, BaseNode)
            node = node_cls.model_validate(node_data)
            store.add_node(node)

        for edge_data in data.get("edges", []):
            rel = Relationship.model_validate(edge_data)
            store.add_edge(rel)

        logger.info(
            "Graph loaded from %s (%d nodes, %d edges)",
            path,
            store._graph.number_of_nodes(),
            store._graph.number_of_edges(),
        )
        return store

    # ------------------------------------------------------------------
    # Convenience / statistics
    # ------------------------------------------------------------------

    @property
    def node_count(self) -> int:
        return self._graph.number_of_nodes()

    @property
    def edge_count(self) -> int:
        return self._graph.number_of_edges()

    def universe_stats(self) -> Dict[str, Dict[str, int]]:
        """Return node and edge counts per universe."""
        stats: Dict[str, Dict[str, int]] = {}
        for universe in Universe:
            prefix = f"{universe.value}::"
            node_count = sum(
                1 for nid in self._graph.nodes if nid.startswith(prefix)
            )
            edge_count = sum(
                1
                for u, v in self._graph.edges()
                if u.startswith(prefix) and v.startswith(prefix)
            )
            stats[universe.value] = {"nodes": node_count, "edges": edge_count}
        return stats

    def __repr__(self) -> str:  # pragma: no cover
        return f"GraphStore(nodes={self.node_count}, edges={self.edge_count})"
