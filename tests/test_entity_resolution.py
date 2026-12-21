"""Tests for animelore/entity_resolution.py."""
from __future__ import annotations

import pytest

from animelore.entity_resolution import AliasResolver
from animelore.graph_store import GraphStore
from animelore.models import CharacterNode, Universe


def test_exact_and_token_order_resolution():
    resolver = AliasResolver()
    resolver.register(Universe.jujutsu_kaisen, "Gojo Satoru", "jujutsu_kaisen::gojo_satoru")
    assert resolver.resolve(Universe.jujutsu_kaisen, "gojo satoru") == "jujutsu_kaisen::gojo_satoru"
    assert resolver.resolve(Universe.jujutsu_kaisen, "Satoru Gojo") == "jujutsu_kaisen::gojo_satoru"
    # Never leaks across universes
    assert resolver.resolve(Universe.one_piece, "Satoru Gojo") is None


def test_fuzzy_resolution_universe_scoped():
    resolver = AliasResolver(enable_fuzzy=True, fuzzy_threshold=0.85)
    resolver.register(Universe.one_piece, "Monkey D. Luffy", "one_piece::monkey_d_luffy")
    assert resolver.resolve(Universe.one_piece, "Monky D. Luffy") == "one_piece::monkey_d_luffy"
    assert resolver.resolve(Universe.one_punch_man, "Monky D. Luffy") is None


def test_cross_universe_alias_registration_rejected():
    resolver = AliasResolver()
    with pytest.raises(ValueError, match="Cannot register alias"):
        resolver.register(Universe.one_piece, "Gojo", "jujutsu_kaisen::satoru_gojo")


def test_find_mentions_and_serialization():
    gs = GraphStore()
    gs.add_node(
        CharacterNode(
            id="one_piece::monkey_d_luffy",
            name="Monkey D. Luffy",
            aliases=["Straw Hat Luffy"],
        )
    )
    resolver = AliasResolver()
    count = resolver.register_from_graph(gs)
    assert count == 2

    mentions = resolver.find_mentions(Universe.one_piece, "What did Straw Hat Luffy do?")
    assert mentions == ["one_piece::monkey_d_luffy"]

    restored = AliasResolver.from_dict(resolver.to_dict())
    assert restored.resolve(Universe.one_piece, "Luffy D Monkey") == "one_piece::monkey_d_luffy"
