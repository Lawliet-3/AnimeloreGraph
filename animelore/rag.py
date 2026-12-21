"""
GraphRAG synthesis layer combining retrieved graph subgraphs with free/local
or cloud LLMs (plus a deterministic, citation-backed extractive fallback).
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from .entity_resolution import AliasResolver
from .llm import LLMConfig, build_openai_client
from .models import Universe
from .query_engine import PathResult, QueryEngine, RetrievalContext

logger = logging.getLogger(__name__)

_AGGREGATE_RE = re.compile(
    r"\b(how many|count|total|statistics|stats|overview|most connected|top|summary|summarize|list all)\b",
    re.IGNORECASE,
)

_SYNTHESIS_SYSTEM_PROMPT = """\
You are an accurate anime lore assistant answering questions using ONLY the
provided knowledge graph context.
Rules:
- Never mix facts across different fictional universes.
- Cite node IDs or relationship triples inline (e.g. [one_piece::monkey_d_luffy]).
- If the context does not contain enough information, state that clearly.
- Keep answers concise, factual, and grounded in the listed evidence.
"""


@dataclass
class Citation:
    """A graph edge citation supporting a synthesized answer."""

    source_id: str
    relation: str
    target_id: str
    evidence: Optional[str] = None
    source_url: Optional[str] = None


@dataclass
class AnswerResult:
    """Final output returned by ``GraphRAGSynthesizer.answer`` / ``pipeline.ask``."""

    question: str
    answer: str
    universe: Optional[str]
    seed_nodes: List[str] = field(default_factory=list)
    connecting_paths: List[PathResult] = field(default_factory=list)
    citations: List[Citation] = field(default_factory=list)
    context_text: str = ""
    used_llm: bool = False
    model: Optional[str] = None


def _is_aggregate_query(question: str) -> bool:
    return bool(_AGGREGATE_RE.search(question))


def _format_aggregate_summary(
    query_engine: QueryEngine,
    universe: Optional[Universe] = None,
) -> str:
    stats = query_engine.aggregate_stats(universe=universe)
    lines: List[str] = []
    for stat in stats:
        type_str = ", ".join(f"{k}: {v}" for k, v in sorted(stat.node_type_counts.items()))
        rel_str = ", ".join(f"{k}: {v}" for k, v in sorted(stat.relation_type_counts.items()))
        lines.append(
            f"- {stat.universe}: {stat.total_nodes} nodes ({type_str or 'none'}), "
            f"{stat.total_edges} edges ({rel_str or 'none'})"
        )
    top_nodes = query_engine.find_highly_connected_nodes(universe=universe, top_k=5)
    if top_nodes:
        top_str = ", ".join(f"{nid} (degree={deg})" for nid, deg in top_nodes)
        lines.append(f"- Most connected: {top_str}")
    return "\n".join(lines)


def _build_citations(edges: List[Dict[str, Any]]) -> List[Citation]:
    citations: List[Citation] = []
    for edge in edges:
        props = edge.get("properties") or {}
        citations.append(
            Citation(
                source_id=edge.get("source_id", ""),
                relation=edge.get("relation", ""),
                target_id=edge.get("target_id", ""),
                evidence=props.get("evidence"),
                source_url=props.get("source_url"),
            )
        )
    return citations


def _extractive_answer(context: RetrievalContext, node_names: Dict[str, str]) -> str:
    """Build a readable, citation-backed answer directly from retrieved graph facts."""
    parts: List[str] = []

    if context.aggregate_summary:
        parts.append("Graph summary:")
        parts.append(context.aggregate_summary)

    if context.seed_nodes:
        seed_labels = [node_names.get(nid, nid) for nid in context.seed_nodes]
        parts.append(f"Matched entities: {', '.join(seed_labels)}.")

    if context.connecting_paths:
        parts.append("Key connections:")
        for p in context.connecting_paths[:5]:
            pretty = " -> ".join(node_names.get(nid, nid) for nid in p.path)
            parts.append(f"- {pretty} ({p.hops} hops)")

    if context.edges:
        parts.append("Grounded facts:")
        for edge in context.edges[:10]:
            src_id = edge.get("source_id", "")
            tgt_id = edge.get("target_id", "")
            rel = edge.get("relation", "")
            src_name = node_names.get(src_id, src_id)
            tgt_name = node_names.get(tgt_id, tgt_id)
            ev = (edge.get("properties") or {}).get("evidence")
            if ev:
                parts.append(f"- {src_name} {rel} {tgt_name} (\"{ev}\") [{src_id}]")
            else:
                parts.append(f"- {src_name} {rel} {tgt_name} [{src_id}]")

    if not parts:
        return "No matching facts were found in the knowledge graph for this question."
    return "\n".join(parts)


class GraphRAGSynthesizer:
    """
    Synthesizes grounded, citation-backed answers from ``QueryEngine`` retrievals.

    Supports any OpenAI-compatible free/local or cloud LLM (via ``LLMConfig``),
    and falls back cleanly to extractive graph synthesis when no LLM client is
    available or reachable.
    """

    def __init__(
        self,
        llm_config: Optional[LLMConfig] = None,
        client: Optional[Any] = None,
        temperature: float = 0.0,
        strict_llm: bool = False,
    ) -> None:
        self.llm_config = llm_config
        self._client = client
        self._client_initialized = client is not None
        self.temperature = temperature
        self.strict_llm = strict_llm
        self.model = llm_config.effective_model("synthesis") if llm_config else None

    def _get_client(self) -> Optional[Any]:
        if not self._client_initialized:
            self._client_initialized = True
            if self.llm_config is not None:
                self._client = build_openai_client(self.llm_config)
        return self._client

    def answer(
        self,
        question: str,
        query_engine: QueryEngine,
        universe: Optional[Universe] = None,
        top_k: int = 5,
        hops: int = 2,
        alias_resolver: Optional[AliasResolver] = None,
        use_llm: bool = True,
    ) -> AnswerResult:
        """Retrieve relevant graph context and synthesize a cited answer."""
        context = query_engine.hybrid_retrieve(
            query_text=question,
            universe=universe,
            top_k=top_k,
            hops=hops,
            alias_resolver=alias_resolver,
        )
        if _is_aggregate_query(question):
            context.aggregate_summary = _format_aggregate_summary(
                query_engine, universe=universe
            )

        context_text = context.format_context()
        citations = _build_citations(context.edges)
        node_names = {
            n["id"]: n.get("name", n["id"])
            for n in context.nodes
            if "id" in n
        }

        if use_llm:
            client = self._get_client()
            if client is not None and self.model:
                try:
                    user_prompt = (
                        f"Context:\n{context_text}\n\n"
                        f"Question: {question}\n\n"
                        "Answer strictly from the context above with inline citations."
                    )
                    resp = client.chat.completions.create(
                        model=self.model,
                        temperature=self.temperature,
                        messages=[
                            {"role": "system", "content": _SYNTHESIS_SYSTEM_PROMPT},
                            {"role": "user", "content": user_prompt},
                        ],
                    )
                    content = (resp.choices[0].message.content or "").strip()
                    if content:
                        return AnswerResult(
                            question=question,
                            answer=content,
                            universe=context.universe,
                            seed_nodes=context.seed_nodes,
                            connecting_paths=context.connecting_paths,
                            citations=citations,
                            context_text=context_text,
                            used_llm=True,
                            model=self.model,
                        )
                except Exception as exc:
                    if self.strict_llm:
                        raise
                    logger.warning(
                        "LLM synthesis failed (%s); falling back to extractive answer.",
                        exc,
                    )

        return AnswerResult(
            question=question,
            answer=_extractive_answer(context, node_names),
            universe=context.universe,
            seed_nodes=context.seed_nodes,
            connecting_paths=context.connecting_paths,
            citations=citations,
            context_text=context_text,
            used_llm=False,
            model=None,
        )
