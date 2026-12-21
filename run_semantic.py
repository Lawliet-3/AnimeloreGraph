"""Run a local semantic search + GraphRAG demo.

Works out of the box with ZERO API keys using the free offline
``LocalHashEmbedder`` and ``HeuristicExtractor``. Automatically upgrades to
configured free/cloud providers (Gemini, Groq, OpenRouter, HuggingFace, OpenAI)
or an explicit ``--provider`` (e.g. ``--provider ollama``).
"""
from __future__ import annotations

import argparse
import os
from typing import Optional

from animelore import AnimeloreGraphPipeline, Universe, create_embedder

_CLOUD_ENV_KEYS = (
    "GEMINI_API_KEY",
    "GOOGLE_API_KEY",
    "GROQ_API_KEY",
    "OPENROUTER_API_KEY",
    "HF_TOKEN",
    "OPENAI_API_KEY",
)


def _has_cloud_key() -> bool:
    return any(os.getenv(k) for k in _CLOUD_ENV_KEYS)


def _build_pipeline(provider: Optional[str], model: Optional[str]) -> AnimeloreGraphPipeline:
    if provider is not None or _has_cloud_key():
        embed_backend = "local"
        if provider in {"ollama", "gemini", "openai"}:
            embed_backend = provider
        elif os.getenv("OPENAI_API_KEY") and not provider:
            embed_backend = "openai"
        try:
            embed_fn = create_embedder(embed_backend)
        except Exception:
            embed_fn = create_embedder("local")
        return AnimeloreGraphPipeline(
            provider=provider,
            model=model,
            embed_fn=embed_fn,
        )
    return AnimeloreGraphPipeline.create_local()


def main() -> None:
    parser = argparse.ArgumentParser(description="AnimeloreGraph semantic search & GraphRAG demo")
    parser.add_argument(
        "--provider",
        default=None,
        help="Optional LLM provider (ollama, gemini, groq, openrouter, huggingface, openai).",
    )
    parser.add_argument("--model", default=None, help="Optional model override.")
    args = parser.parse_args()

    pipeline = _build_pipeline(args.provider, args.model)
    using_offline = pipeline._extractor.model == "heuristic-regex-v1"
    print(
        f"Running with extractor={pipeline._extractor.model} "
        f"({'offline/free' if using_offline else 'LLM'})"
    )

    passages = [
        "Monkey D. Luffy is the captain of the Straw Hat Pirates.",
        "Roronoa Zoro is a swordsman in the Straw Hat Pirates.",
        "Monkey D. Luffy fought Buggy.",
        "Monkey D. Luffy wields Gomu Gomu no Mi.",
        "Monkey D. Luffy participated in Marineford War.",
        "Marineford War occurred at Marineford.",
    ]
    for text in passages:
        pipeline.ingest(text=text, universe=Universe.one_piece, auto_index=True)

    print("\nSemantic hits for 'straw hat captain':")
    results = pipeline.query_semantic(
        query_text="straw hat captain",
        top_k=5,
        universe=Universe.one_piece,
    )
    for hit in results:
        print(f"- {hit.node_id} (score={hit.score:.3f})")

    print("\nMulti-hop paths (Roronoa Zoro <-> Marineford, undirected):")
    paths = pipeline.query_paths(
        "one_piece::roronoa_zoro",
        "one_piece::marineford",
        max_hops=4,
        undirected=True,
    )
    for p in paths:
        print(f"- {' -> '.join(p.path)} ({p.hops} hops)")

    print("\nGraphRAG answer:")
    ans = pipeline.ask(
        "Who participated in Marineford War and what faction is Monkey D. Luffy in?",
        universe=Universe.one_piece,
        use_llm=not using_offline,
    )
    print(ans.answer)


if __name__ == "__main__":
    main()
