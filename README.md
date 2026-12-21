# AnimeloreGraph

**Multi-Universe Anime Lore GraphRAG System**

An advanced Knowledge Graph Augmented Generation (GraphRAG) engine designed for deep multi-hop reasoning, semantic search, grounded Q&A synthesis, and aggregate global queries across multiple complex fictional domains — with **zero-cost local/free model support** (no GPT required).

Initial reference datasets: **One Piece**, **Jujutsu Kaisen**, **One Punch Man**.

---

## Architecture

```
animelore/
├── models.py             # Strict Pydantic ontology, domain/range rules, Unicode-safe namespace IDs
├── llm.py                # Multi-provider OpenAI-compatible config (Ollama, Gemini, Groq, OpenRouter, HF, OpenAI)
├── graph_store.py        # NetworkX MultiDiGraph with smart merge, evidence accumulation, bidirectional traversal
├── entity_resolution.py  # Universe-scoped alias, token-order, fuzzy matching, and mention detection
├── embeddings.py         # VectorStore (in-memory w/ JSON persistence, Qdrant UUID5) + LocalHash / ST / API embedders
├── scraper.py            # NS_0/gzip sitemap crawler, retry/backoff, portable-infobox parser, tiktoken chunker
├── extractor.py          # instructor extraction (temp=0.0), chunked extraction, infobox extractor, HeuristicExtractor
├── query_engine.py       # Directed/undirected multi-hop paths, semantic search, hybrid GraphRAG retrieval
├── rag.py                # GraphRAGSynthesizer with aggregate routing, citations, and extractive fallback
├── pipeline.py           # End-to-end AnimeloreGraphPipeline orchestrator + checkpointed persistence
├── visualizer.py         # Self-contained offline HTML force-directed graph explorer
├── cli.py                # `animelore` CLI (demo, stats, search, paths, ask, ingest, visualize)
└── data/
    └── sample_lore.json  # Bundled multi-universe sample graph (One Piece, JJK, OPM)
tests/
├── test_models.py
├── test_graph_store.py
├── test_extractor.py
├── test_query_engine.py
├── test_scraper.py
├── test_embeddings.py
├── test_entity_resolution.py
├── test_pipeline.py
└── test_cli.py
```

---

## Strict Ontology

### Node Types
| Label | Description |
|-------|-------------|
| `Character` | Humanoids, heroes, villains, pirates, sorcerers |
| `Faction` | Organised crews, institutions, military branches |
| `Ability` | Power mechanics, techniques, magical attributes |
| `Location` | Geographic landmarks, cities, islands |
| `Event` | Battles, historical arcs, structured incidents |

### Edge Types (Enforced at Extraction & Storage)
| Relationship | Direction |
|-------------|-----------|
| `MEMBER_OF` | `(:Character)→(:Faction)` |
| `ALLIED_WITH` | `(:Character)→(:Character)` |
| `FOUGHT` | `(:Character)→(:Character)` |
| `WIELDS` | `(:Character)→(:Ability)` |
| `OCCURRED_AT` | `(:Event)→(:Location)` |
| `PARTICIPATED_IN` | `(:Character)→(:Event)` |

Every node ID follows `universe::lowercase_snake_case_name` (Unicode normalized, hash fallback for non-ASCII names like kanji). Cross-universe edges and ontology type violations are hard-rejected.

---

## Free & Multi-Provider Model Support (No GPT Lock-In)

| Provider | Cost / Key Env Var | Default Model | Embeddings |
|----------|--------------------|---------------|------------|
| `local` (`create_local`) | 100% offline / no key | `HeuristicExtractor` | `LocalHashEmbedder` |
| `ollama` | Local / no key | `qwen2.5:7b` | `nomic-embed-text` |
| `gemini` | Free tier / `GEMINI_API_KEY` or `GOOGLE_API_KEY` | `gemini-2.5-flash` | `gemini-embedding-001` |
| `groq` | Free tier / `GROQ_API_KEY` | `llama-3.3-70b-versatile` | use `local` or `sentence-transformers` |
| `openrouter` | Free `:free` tier / `OPENROUTER_API_KEY` | `meta-llama/llama-3.3-70b-instruct:free` | use `local` or `sentence-transformers` |
| `huggingface` | Free router / `HF_TOKEN` | `Qwen/Qwen2.5-7B-Instruct` | use `local` or `sentence-transformers` |
| `openai` | Paid / `OPENAI_API_KEY` | `gpt-4o-mini` | `text-embedding-3-small` |
| `custom` | Any OpenAI-compatible `base_url` | user-supplied | user-supplied |

When no explicit `provider` is passed, `resolve_llm_config()` auto-detects environment variables in free-first order (`GEMINI_API_KEY` → `GROQ_API_KEY` → `OPENROUTER_API_KEY` → `HF_TOKEN` → `OPENAI_API_KEY` → local `ollama`).

---

## Installation

```bash
pip install -e ".[llm,dev]"
# Optional extras:
#   pip install -e ".[qdrant]"
#   pip install -e ".[local-embeddings]"
```

---

## Quick Start (Zero API Keys Required)

```bash
# Run the offline demo using bundled heuristic extraction + hash embeddings
python run_semantic.py

# Explore the bundled multi-universe sample dataset via CLI
animelore demo
animelore stats
animelore search "rubber pirate captain" --universe one_piece
animelore paths one_piece::roronoa_zoro one_piece::marineford --undirected
animelore ask "How is Satoru Gojo connected to Shibuya Incident?" --universe jujutsu_kaisen --no-llm

# Export a self-contained interactive HTML graph explorer (no CDN needed)
animelore visualize --out explorer.html
```

---

## Python API Usage

```python
from animelore import AnimeloreGraphPipeline, Universe

# Option A: 100% free & offline
pipeline = AnimeloreGraphPipeline.create_local()

# Option B: Free local Ollama or free cloud tier (Gemini / Groq / OpenRouter)
# pipeline = AnimeloreGraphPipeline(provider="ollama", model="qwen2.5:7b", embed_backend="local")
# pipeline = AnimeloreGraphPipeline(provider="gemini", embed_backend="local")

pipeline.ingest(
    text="Monkey D. Luffy is the captain of the Straw Hat Pirates. Roronoa Zoro is a swordsman in the Straw Hat Pirates.",
    universe=Universe.one_piece,
    auto_index=True,
)

# Register alias (persisted on node and across save/load)
pipeline.register_alias("one_piece::monkey_d_luffy", "Straw Hat Captain")

# Bidirectional multi-hop path query (finds Zoro -> Straw Hat Pirates <- Luffy)
paths = pipeline.query_paths(
    source_id="one_piece::roronoa_zoro",
    target_id="one_piece::monkey_d_luffy",
    max_hops=3,
    undirected=True,
)

# Grounded GraphRAG Q&A with citations (uses LLM if reachable, else extractive fallback)
answer = pipeline.ask("Who is in the Straw Hat Pirates?", universe=Universe.one_piece)
print(answer.answer)

# Save / load (graph, aliases, ingested URLs, and sidecar vectors)
pipeline.save("knowledge_graph.json")
pipeline2 = AnimeloreGraphPipeline.load("knowledge_graph.json", embed_backend="local")
```

### Sitemap Ingestion (Infobox + Chunking + Checkpoints)

```python
summaries = pipeline.ingest_from_sitemap(
    universe=Universe.one_piece,
    max_pages=25,
    chunk_max_tokens=1200,
    use_infobox=True,
    checkpoint_path="checkpoints/one_piece.json",
    auto_index=True,
)
```

---

## Development & Tests

```bash
ruff check animelore tests run_semantic.py
mypy animelore
pytest tests/ -v
```
