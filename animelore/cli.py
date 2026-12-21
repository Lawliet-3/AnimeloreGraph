"""
Command-line interface for AnimeloreGraph.

Usage examples:
    animelore demo
    animelore stats
    animelore search "straw hat captain" --universe one_piece
    animelore paths one_piece::monkey_d_luffy one_piece::roronoa_zoro --undirected
    animelore ask "How is Luffy connected to Ace?" --universe one_piece --no-llm
    animelore ingest --universe one_piece --text "Sanji is the chef of the Straw Hat Pirates." --out graph.json
    animelore visualize --out explorer.html
"""
from __future__ import annotations

import argparse
from typing import List, Optional

from .data import SAMPLE_LORE_PATH, load_sample_pipeline
from .models import Universe
from .pipeline import AnimeloreGraphPipeline
from .visualizer import export_graph_html


def _load_pipeline(
    graph_path: Optional[str],
    embed_backend: str = "local",
    provider: Optional[str] = None,
    model: Optional[str] = None,
    offline: bool = True,
) -> AnimeloreGraphPipeline:
    if graph_path:
        pipeline = AnimeloreGraphPipeline.load(
            graph_path,
            embed_backend=embed_backend,
            provider=provider,
            offline_fallback=offline,
        )
        if len(pipeline._vectors) == 0:  # type: ignore[arg-type]
            pipeline.reindex_all()
        return pipeline
    return load_sample_pipeline(embed_backend=embed_backend)


def _cmd_demo(args: argparse.Namespace) -> int:
    pipeline = load_sample_pipeline(embed_backend=args.embed_backend)
    print("=== AnimeloreGraph Offline Demo (0 API keys required) ===")
    stats = pipeline.query_aggregate()
    print("\n1) Aggregate stats:")
    for s in stats:
        print(f"   - {s.universe}: {s.total_nodes} nodes, {s.total_edges} edges")

    print("\n2) Undirected multi-hop path (Zoro <-> Marineford):")
    paths = pipeline.query_paths(
        "one_piece::roronoa_zoro",
        "one_piece::marineford",
        max_hops=4,
        undirected=True,
    )
    if paths:
        print(f"   - {' -> '.join(paths[0].path)} ({paths[0].hops} hops)")
    else:
        print("   - No path found")

    print("\n3) Semantic search ('rubber pirate captain' in one_piece):")
    hits = pipeline.query_semantic(
        "rubber pirate captain",
        top_k=3,
        universe=Universe.one_piece,
    )
    for h in hits:
        print(f"   - {h.node_id} (score={h.score:.3f})")

    print("\n4) Grounded GraphRAG Q&A ('How is Satoru Gojo connected to Shibuya Incident?'):")
    ans = pipeline.ask(
        "How is Satoru Gojo connected to Shibuya Incident?",
        universe=Universe.jujutsu_kaisen,
        use_llm=False,
    )
    print(ans.answer)
    return 0


def _cmd_stats(args: argparse.Namespace) -> int:
    pipeline = _load_pipeline(args.graph, embed_backend=args.embed_backend)
    universe = Universe(args.universe) if args.universe else None
    for s in pipeline.query_aggregate(universe=universe):
        print(f"{s.universe}: {s.total_nodes} nodes, {s.total_edges} edges")
        print(f"  node_types: {s.node_type_counts}")
        print(f"  relation_types: {s.relation_type_counts}")
    return 0


def _cmd_search(args: argparse.Namespace) -> int:
    pipeline = _load_pipeline(args.graph, embed_backend=args.embed_backend)
    universe = Universe(args.universe) if args.universe else None
    hits = pipeline.query_semantic(args.query, top_k=args.top_k, universe=universe)
    for h in hits:
        name = (h.node_data or {}).get("name", h.node_id)
        print(f"- {h.node_id} ({name}) score={h.score:.3f}")
    return 0


def _cmd_paths(args: argparse.Namespace) -> int:
    pipeline = _load_pipeline(args.graph, embed_backend=args.embed_backend)
    paths = pipeline.query_paths(
        args.source,
        args.target,
        max_hops=args.max_hops,
        undirected=args.undirected,
    )
    if not paths:
        print("No paths found.")
        return 0
    for p in paths:
        print(f"- ({p.hops} hops) {' -> '.join(p.path)}")
    return 0


def _cmd_ask(args: argparse.Namespace) -> int:
    pipeline = _load_pipeline(
        args.graph,
        embed_backend=args.embed_backend,
        provider=args.provider,
        offline=args.no_llm,
    )
    universe = Universe(args.universe) if args.universe else None
    res = pipeline.ask(
        args.question,
        universe=universe,
        top_k=args.top_k,
        hops=args.hops,
        use_llm=not args.no_llm,
    )
    print(res.answer)
    return 0


def _cmd_ingest(args: argparse.Namespace) -> int:
    universe = Universe(args.universe)
    if args.provider:
        pipeline = AnimeloreGraphPipeline(
            provider=args.provider,
            model=args.model,
            embed_backend=args.embed_backend,
        )
    else:
        pipeline = AnimeloreGraphPipeline.create_local()
    summary = pipeline.ingest(args.text, universe=universe, auto_index=True)
    print(f"Ingested: +{summary['nodes_added']} nodes, +{summary['edges_added']} edges")
    if args.out:
        pipeline.save(args.out)
        print(f"Saved graph to {args.out}")
    return 0


def _cmd_visualize(args: argparse.Namespace) -> int:
    graph_path = args.graph or str(SAMPLE_LORE_PATH)
    pipeline = AnimeloreGraphPipeline.load(graph_path, offline_fallback=True)
    universe = Universe(args.universe) if args.universe else None
    out = export_graph_html(
        pipeline.graph,
        output_path=args.out,
        universe=universe,
        title=args.title,
    )
    print(f"Wrote interactive graph explorer to {out}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="animelore",
        description="AnimeloreGraph — Multi-Universe Anime Lore GraphRAG CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_demo = sub.add_parser("demo", help="Run zero-API-key demo on bundled sample lore.")
    p_demo.add_argument("--embed-backend", default="local")
    p_demo.set_defaults(func=_cmd_demo)

    p_stats = sub.add_parser("stats", help="Display node and edge statistics.")
    p_stats.add_argument("--graph", default=None, help="Path to graph JSON (defaults to sample).")
    p_stats.add_argument("--universe", default=None, choices=[u.value for u in Universe])
    p_stats.add_argument("--embed-backend", default="local")
    p_stats.set_defaults(func=_cmd_stats)

    p_search = sub.add_parser("search", help="Run semantic search over graph nodes.")
    p_search.add_argument("query")
    p_search.add_argument("--graph", default=None)
    p_search.add_argument("--universe", default=None, choices=[u.value for u in Universe])
    p_search.add_argument("--top-k", type=int, default=5)
    p_search.add_argument("--embed-backend", default="local")
    p_search.set_defaults(func=_cmd_search)

    p_paths = sub.add_parser("paths", help="Find multi-hop paths between two node IDs.")
    p_paths.add_argument("source")
    p_paths.add_argument("target")
    p_paths.add_argument("--graph", default=None)
    p_paths.add_argument("--max-hops", type=int, default=4)
    p_paths.add_argument("--undirected", action="store_true")
    p_paths.add_argument("--embed-backend", default="local")
    p_paths.set_defaults(func=_cmd_paths)

    p_ask = sub.add_parser("ask", help="Answer a question via hybrid GraphRAG.")
    p_ask.add_argument("question")
    p_ask.add_argument("--graph", default=None)
    p_ask.add_argument("--universe", default=None, choices=[u.value for u in Universe])
    p_ask.add_argument("--top-k", type=int, default=5)
    p_ask.add_argument("--hops", type=int, default=2)
    p_ask.add_argument("--provider", default=None)
    p_ask.add_argument("--embed-backend", default="local")
    p_ask.add_argument("--no-llm", action="store_true", help="Use deterministic extractive synthesis.")
    p_ask.set_defaults(func=_cmd_ask)

    p_ingest = sub.add_parser("ingest", help="Ingest text into a knowledge graph.")
    p_ingest.add_argument("--universe", required=True, choices=[u.value for u in Universe])
    p_ingest.add_argument("--text", required=True)
    p_ingest.add_argument("--out", default=None)
    p_ingest.add_argument("--provider", default=None)
    p_ingest.add_argument("--model", default=None)
    p_ingest.add_argument("--embed-backend", default="local")
    p_ingest.set_defaults(func=_cmd_ingest)

    p_viz = sub.add_parser("visualize", help="Export interactive offline HTML graph explorer.")
    p_viz.add_argument("--graph", default=None)
    p_viz.add_argument("--universe", default=None, choices=[u.value for u in Universe])
    p_viz.add_argument("--out", default="animelore_graph.html")
    p_viz.add_argument("--title", default="AnimeloreGraph Explorer")
    p_viz.set_defaults(func=_cmd_visualize)

    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
