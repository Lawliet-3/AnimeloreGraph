"""Bundled offline sample datasets for AnimeloreGraph."""
from __future__ import annotations

from pathlib import Path
from typing import Optional

from ..pipeline import AnimeloreGraphPipeline

SAMPLE_LORE_PATH = Path(__file__).parent / "sample_lore.json"


def load_sample_pipeline(
    embed_backend: str = "local",
    auto_index: bool = True,
    graph_path: Optional[Path] = None,
) -> AnimeloreGraphPipeline:
    """Load the bundled multi-universe sample graph ready for offline querying."""
    path = graph_path or SAMPLE_LORE_PATH
    pipeline = AnimeloreGraphPipeline.load(
        path,
        embed_backend=embed_backend,
        offline_fallback=True,
    )
    if auto_index:
        pipeline.reindex_all()
    return pipeline
