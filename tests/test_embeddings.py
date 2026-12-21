"""Tests for animelore/embeddings.py."""
from __future__ import annotations

import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from animelore.embeddings import (
    InMemoryVectorStore,
    LocalHashEmbedder,
    QdrantVectorStore,
    _cosine_similarity,
    _deterministic_point_id,
    create_embedder,
    create_vector_store,
)


def test_local_hash_embedder_deterministic_and_semantic():
    emb = LocalHashEmbedder(dim=256)
    v1 = emb("Monkey D. Luffy captain of the Straw Hat Pirates")
    v2 = emb("Straw Hat pirate captain Luffy")
    v3 = emb("Tokyo Jujutsu High cursed technique domain expansion")

    assert len(v1) == 256
    assert v1 == emb("Monkey D. Luffy captain of the Straw Hat Pirates")
    assert _cosine_similarity(v1, v2) > _cosine_similarity(v1, v3)


def test_in_memory_vector_store_persistence_and_filter():
    store = InMemoryVectorStore()
    store.upsert("one_piece::luffy", [1.0, 0.0], metadata={"name": "Luffy"})
    store.upsert("jujutsu_kaisen::gojo", [0.95, 0.05], metadata={"name": "Gojo"})

    hits = store.query([1.0, 0.0], top_k=5, universe_filter="one_piece")
    assert [nid for nid, _ in hits] == ["one_piece::luffy"]

    with tempfile.TemporaryDirectory() as tmpdir:
        path = Path(tmpdir) / "vectors.json"
        store.save(path)
        loaded = InMemoryVectorStore.load(path)
        assert len(loaded) == 2
        hits2 = loaded.query([1.0, 0.0], top_k=5, universe_filter="jujutsu_kaisen")
        assert [nid for nid, _ in hits2] == ["jujutsu_kaisen::gojo"]

    store.delete("one_piece::luffy")
    assert len(store) == 1


def test_qdrant_deterministic_point_id_and_query_points():
    pid1 = _deterministic_point_id("one_piece::monkey_d_luffy")
    pid2 = _deterministic_point_id("one_piece::monkey_d_luffy")
    pid3 = _deterministic_point_id("jujutsu_kaisen::satoru_gojo")
    assert pid1 == pid2
    assert pid1 != pid3

    mock_client = MagicMock()
    mock_client.get_collections.return_value = SimpleNamespace(collections=[])
    mock_client.query_points.return_value = SimpleNamespace(
        points=[SimpleNamespace(payload={"node_id": "one_piece::luffy"}, score=0.91)]
    )

    with (
        patch("animelore.embeddings._QDRANT_AVAILABLE", True),
        patch("animelore.embeddings.QdrantClient", return_value=mock_client, create=True),
        patch("animelore.embeddings.Distance", SimpleNamespace(COSINE="COSINE"), create=True),
        patch("animelore.embeddings.VectorParams", lambda **kw: kw, create=True),
        patch("animelore.embeddings.PointStruct", lambda **kw: kw, create=True),
        patch("animelore.embeddings.Filter", lambda **kw: kw, create=True),
        patch("animelore.embeddings.FieldCondition", lambda **kw: kw, create=True),
        patch("animelore.embeddings.MatchValue", lambda **kw: kw, create=True),
    ):
        qstore = QdrantVectorStore(url="http://localhost:6333", collection_name="test", vector_size=2)
        qstore.upsert("one_piece::luffy", [1.0, 0.0])
        upsert_points = mock_client.upsert.call_args.kwargs["points"]
        assert upsert_points[0]["id"] == _deterministic_point_id("one_piece::luffy")

        hits = qstore.query([1.0, 0.0], top_k=3, universe_filter="one_piece")
        assert hits == [("one_piece::luffy", 0.91)]

        qstore.delete("one_piece::luffy")
        assert mock_client.delete.call_args.kwargs["points_selector"] == [
            _deterministic_point_id("one_piece::luffy")
        ]


def test_factories():
    assert isinstance(create_vector_store("memory"), InMemoryVectorStore)
    assert isinstance(create_embedder("local", dim=64), LocalHashEmbedder)
    with pytest.raises(ValueError, match="Unknown vector store"):
        create_vector_store("invalid")
    with pytest.raises(ValueError, match="Unknown embedder"):
        create_embedder("invalid")
