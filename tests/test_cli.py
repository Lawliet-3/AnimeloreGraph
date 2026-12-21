"""Tests for animelore/cli.py and animelore/visualizer.py."""
from __future__ import annotations

import tempfile
from pathlib import Path

from animelore.cli import main


def test_cli_demo_stats_search_paths_ask(capsys):
    assert main(["demo"]) == 0
    out = capsys.readouterr().out
    assert "AnimeloreGraph Offline Demo" in out
    assert "one_piece" in out

    assert main(["stats", "--universe", "jujutsu_kaisen"]) == 0
    assert "jujutsu_kaisen:" in capsys.readouterr().out

    assert main(["search", "Limitless", "--universe", "jujutsu_kaisen", "--top-k", "3"]) == 0
    assert "jujutsu_kaisen::" in capsys.readouterr().out

    assert main([
        "paths",
        "one_piece::roronoa_zoro",
        "one_piece::marineford",
        "--undirected",
    ]) == 0
    assert "hops" in capsys.readouterr().out

    assert main([
        "ask",
        "What did Saitama fight?",
        "--universe",
        "one_punch_man",
        "--no-llm",
    ]) == 0
    assert "Saitama" in capsys.readouterr().out


def test_cli_visualize_creates_self_contained_html():
    with tempfile.TemporaryDirectory() as tmpdir:
        out_path = Path(tmpdir) / "explorer.html"
        assert main(["visualize", "--out", str(out_path)]) == 0
        assert out_path.exists()
        content = out_path.read_text(encoding="utf-8")
        assert "<canvas id=\"graph\">" in content
        assert "one_piece::monkey_d_luffy" in content
        assert "http://" not in content and "https://" not in content
