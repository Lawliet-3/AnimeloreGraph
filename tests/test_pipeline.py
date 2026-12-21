"""End-to-end tests for animelore/pipeline.py and animelore/rag.py."""
from __future__ import annotations

import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

from animelore.data import load_sample_pipeline
from animelore.models import Universe
from animelore.pipeline import AnimeloreGraphPipeline
from animelore.rag import GraphRAGSynthesizer
from animelore.scraper import ScrapedArticle


def test_local_pipeline_ingest_reindex_and_ask():
    pipeline = AnimeloreGraphPipeline.create_local()
    summary = pipeline.ingest_batch(
        [
            {"text": "Monkey D. Luffy is the captain of the Straw Hat Pirates.", "universe": Universe.one_piece},
            {"text": "Roronoa Zoro is a swordsman in the Straw Hat Pirates.", "universe": "one_piece"},
            {"text": "Monkey D. Luffy fought Buggy.", "universe": Universe.one_piece},
        ],
        auto_index=True,
    )
    assert len(summary) == 3
    assert pipeline.stats()["total_nodes"] >= 4
    assert len(pipeline._vectors) >= 4  # type: ignore[arg-type]

    # Undirected path between Zoro and Luffy via Straw Hat Pirates
    paths = pipeline.query_paths(
        "one_piece::roronoa_zoro",
        "one_piece::monkey_d_luffy",
        max_hops=3,
        undirected=True,
    )
    assert len(paths) >= 1

    # Extractive GraphRAG answer with citations
    ans = pipeline.ask("Who is in the Straw Hat Pirates?", universe=Universe.one_piece, use_llm=False)
    assert not ans.used_llm
    assert "Straw Hat Pirates" in ans.answer
    assert len(ans.citations) >= 1


def test_save_load_preserves_aliases_urls_and_vectors():
    pipeline = AnimeloreGraphPipeline.create_local()
    pipeline.ingest(
        "Monkey D. Luffy is the captain of the Straw Hat Pirates.",
        universe=Universe.one_piece,
        auto_index=True,
    )
    pipeline.register_alias("one_piece::monkey_d_luffy", "Straw Hat Captain")
    pipeline._ingested_urls.add("https://onepiece.fandom.com/wiki/Monkey_D._Luffy")

    with tempfile.TemporaryDirectory() as tmpdir:
        path = Path(tmpdir) / "graph.json"
        pipeline.save(path)

        loaded = AnimeloreGraphPipeline.load(path, embed_backend="local", offline_fallback=True)
        assert (
            loaded.alias_resolver.resolve(Universe.one_piece, "Straw Hat Captain")
            == "one_piece::monkey_d_luffy"
        )
        assert "https://onepiece.fandom.com/wiki/Monkey_D._Luffy" in loaded.ingested_urls
        assert len(loaded._vectors) == len(pipeline._vectors)  # type: ignore[arg-type]
        hits = loaded.query_semantic("pirate captain", top_k=2, universe=Universe.one_piece)
        assert len(hits) >= 1


def test_ingest_from_sitemap_infobox_checkpoint_and_resilience():
    scraper = MagicMock()
    scraper.discover_article_urls.return_value = [
        "https://onepiece.fandom.com/wiki/Luffy",
        "https://onepiece.fandom.com/wiki/Broken",
    ]
    scraper.fetch_article.side_effect = [
        ScrapedArticle(
            url="https://onepiece.fandom.com/wiki/Luffy",
            title="Monkey D. Luffy",
            markdown="Monkey D. Luffy fought Buggy.",
            infobox={"affiliations": ["Straw Hat Pirates"]},
            aliases=["Straw Hat Luffy"],
        ),
        None,
    ]

    with tempfile.TemporaryDirectory() as tmpdir:
        ckpt = Path(tmpdir) / "ckpt.json"
        pipeline = AnimeloreGraphPipeline.create_local()
        summaries = pipeline.ingest_from_sitemap(
            universe=Universe.one_piece,
            scraper=scraper,
            checkpoint_path=ckpt,
            checkpoint_every=1,
            auto_index=True,
        )
        assert len(summaries) == 1
        assert ckpt.exists()
        assert pipeline.graph.has_node("one_piece::straw_hat_pirates")
        assert pipeline.graph.has_node("one_piece::buggy")


def test_ask_with_mocked_llm_and_aggregate_routing():
    pipeline = load_sample_pipeline()
    mock_client = MagicMock()
    mock_client.chat.completions.create.return_value = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="Satoru Gojo teaches at Tokyo Jujutsu High [jujutsu_kaisen::satoru_gojo]."))]
    )
    synth = GraphRAGSynthesizer(client=mock_client)
    synth.model = "mock-free-model"
    pipeline._synthesizer = synth

    res = pipeline.ask(
        "Give statistics and tell me how many nodes are in jujutsu kaisen and about Satoru Gojo.",
        universe=Universe.jujutsu_kaisen,
    )
    assert res.used_llm is True
    assert "Aggregate Statistics:" in res.context_text
    assert "Satoru Gojo" in res.answer


def test_bundled_sample_lore_validates_strictly():
    pipeline = load_sample_pipeline()
    stats = pipeline.query_aggregate()
    assert len(stats) == 3
    for s in stats:
        assert s.total_nodes >= 8
        assert s.total_edges >= 10
