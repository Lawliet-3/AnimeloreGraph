"""
Entity resolution utilities for AnimeloreGraph.

Maintains a strictly universe-scoped alias map with:
1. Exact normalized slug lookup.
2. Token-order-invariant matching (e.g. ``'Satoru Gojo'`` ↔ ``'Gojo Satoru'``).
3. Optional high-threshold fuzzy matching within the same universe.
4. Mention detection for hybrid GraphRAG retrieval.
"""
from __future__ import annotations

import difflib
import re
import unicodedata
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Dict, List, Optional, Tuple

from .models import BaseNode, Universe, build_node_id

if TYPE_CHECKING:
    from .graph_store import GraphStore


def _universe_str(universe: Universe | str) -> str:
    return universe.value if isinstance(universe, Universe) else Universe(universe).value


def _alias_key(universe: Universe | str, name: str) -> str:
    """Normalise an alias string to the canonical ``universe::snake_case`` key."""
    return build_node_id(universe, name)


def _name_tokens(name: str) -> Tuple[str, ...]:
    """Return sorted lowercase ASCII alphanumeric tokens for token-order matching."""
    ascii_name = (
        unicodedata.normalize("NFKD", name.strip())
        .encode("ascii", "ignore")
        .decode("ascii")
        .lower()
    )
    tokens = re.findall(r"[a-z0-9]+", ascii_name)
    return tuple(sorted(tokens))


@dataclass
class AliasResolver:
    """Track aliases and resolve them to canonical node IDs (universe-scoped)."""

    alias_map: Dict[str, str] = field(default_factory=dict)
    enable_fuzzy: bool = True
    fuzzy_threshold: float = 0.88
    _token_index: Dict[Tuple[str, Tuple[str, ...]], str] = field(
        default_factory=dict, init=False, repr=False
    )
    _ambiguous_token_keys: set[Tuple[str, Tuple[str, ...]]] = field(
        default_factory=set, init=False, repr=False
    )
    _display_aliases: Dict[str, str] = field(default_factory=dict, init=False, repr=False)

    def __post_init__(self) -> None:
        self._rebuild_indexes()

    def _index_entry(self, key: str, node_id: str, display_name: Optional[str] = None) -> None:
        if "::" not in key:
            return
        u_val, slug = key.split("::", 1)
        tokens = tuple(sorted(t for t in slug.split("_") if t))
        if len(tokens) >= 2:
            token_key = (u_val, tokens)
            if token_key in self._ambiguous_token_keys:
                return
            existing = self._token_index.get(token_key)
            if existing is None or existing == node_id:
                self._token_index[token_key] = node_id
            else:
                self._token_index.pop(token_key, None)
                self._ambiguous_token_keys.add(token_key)
        if display_name:
            self._display_aliases[key] = display_name

    def _rebuild_indexes(self) -> None:
        self._token_index.clear()
        self._ambiguous_token_keys.clear()
        for key, node_id in self.alias_map.items():
            self._index_entry(key, node_id)

    def resolve(
        self,
        universe: Universe | str,
        name: str,
        fuzzy: Optional[bool] = None,
    ) -> Optional[str]:
        """
        Return a canonical node ID for *name* within *universe*.

        Resolution order: exact slug -> token-order-invariant -> fuzzy match.
        Never matches across universes.
        """
        if not name or not name.strip():
            return None
        u_val = _universe_str(universe)
        key = _alias_key(u_val, name)

        # Tier 1: exact normalized match
        exact = self.alias_map.get(key)
        if exact is not None:
            return exact

        # Tier 2: token-order-invariant match (handles e.g. 'Satoru Gojo' vs 'Gojo Satoru')
        tokens = _name_tokens(name)
        if len(tokens) >= 2:
            token_hit = self._token_index.get((u_val, tokens))
            if token_hit is not None:
                return token_hit

        # Tier 3: high-threshold fuzzy match strictly within the same universe
        use_fuzzy = self.enable_fuzzy if fuzzy is None else fuzzy
        slug = key.split("::", 1)[1]
        if use_fuzzy and len(slug) >= 5:
            prefix = f"{u_val}::"
            best_score = 0.0
            best_target: Optional[str] = None
            tied = False
            for alias_key, target_id in self.alias_map.items():
                if not alias_key.startswith(prefix):
                    continue
                candidate_slug = alias_key.split("::", 1)[1]
                if len(candidate_slug) < 5:
                    continue
                score = difflib.SequenceMatcher(None, slug, candidate_slug).ratio()
                if score > best_score:
                    best_score = score
                    best_target = target_id
                    tied = False
                elif score == best_score and best_target != target_id and score >= self.fuzzy_threshold:
                    tied = True
            if best_score >= self.fuzzy_threshold and not tied:
                return best_target
        return None

    def register(self, universe: Universe | str, alias: str, node_id: str) -> None:
        """Register *alias* for the given *node_id* within *universe*."""
        if not alias or not alias.strip():
            return
        u_val = _universe_str(universe)
        target_universe = node_id.split("::")[0] if "::" in node_id else ""
        if target_universe != u_val:
            raise ValueError(
                f"Cannot register alias '{alias}' in universe '{u_val}' "
                f"pointing to node '{node_id}'."
            )
        key = _alias_key(u_val, alias)
        self.alias_map[key] = node_id
        self._index_entry(key, node_id, display_name=alias.strip())

    def register_node(self, node: BaseNode) -> None:
        """Register the node's canonical name (and aliases if present) to its ID."""
        self.register(node.universe, node.name, node.id)
        for alias in node.aliases:
            self.register(node.universe, alias, node.id)

    def register_from_graph(self, graph_store: "GraphStore") -> int:
        """Register names and aliases for every node currently in *graph_store*."""
        count = 0
        for nid in graph_store.iter_node_ids():
            data = graph_store.get_node(nid)
            if not data:
                continue
            u_val = nid.split("::", 1)[0]
            name = data.get("name")
            if name:
                self.register(u_val, str(name), nid)
                count += 1
            for alias in data.get("aliases") or []:
                self.register(u_val, str(alias), nid)
                count += 1
        return count

    def find_mentions(self, universe: Universe | str, text: str) -> List[str]:
        """
        Scan natural-language *text* for known aliases/names in *universe*.

        Returns deduplicated canonical node IDs ordered by longest match first
        so specific multi-word entities rank before shorter substrings.
        """
        if not text or not text.strip():
            return []
        u_val = _universe_str(universe)
        prefix = f"{u_val}::"
        lowered_ascii = (
            unicodedata.normalize("NFKD", text)
            .encode("ascii", "ignore")
            .decode("ascii")
            .lower()
        )
        normalized_text = re.sub(r"[^a-z0-9]+", " ", lowered_ascii).strip()
        if not normalized_text:
            return []
        padded_text = f" {normalized_text} "

        candidates: List[Tuple[int, str, str]] = []
        for alias_key, node_id in self.alias_map.items():
            if not alias_key.startswith(prefix):
                continue
            slug = alias_key.split("::", 1)[1]
            phrase = slug.replace("_", " ").strip()
            if len(phrase) < 3:
                continue
            candidates.append((len(phrase), phrase, node_id))

        candidates.sort(key=lambda item: item[0], reverse=True)
        matched: List[str] = []
        seen: set[str] = set()
        for _length, phrase, node_id in candidates:
            if node_id in seen:
                continue
            if f" {phrase} " in padded_text:
                seen.add(node_id)
                matched.append(node_id)
        return matched

    def snapshot(self) -> Dict[str, str]:
        """Return a shallow copy of the current alias map."""
        return dict(self.alias_map)

    def to_dict(self) -> Dict[str, str]:
        """Serialise the alias map to a JSON-compatible dict."""
        return dict(self.alias_map)

    @classmethod
    def from_dict(
        cls,
        data: Dict[str, str],
        enable_fuzzy: bool = True,
        fuzzy_threshold: float = 0.88,
    ) -> "AliasResolver":
        """Restore an ``AliasResolver`` from a serialised alias map."""
        return cls(
            alias_map=dict(data),
            enable_fuzzy=enable_fuzzy,
            fuzzy_threshold=fuzzy_threshold,
        )
