"""
Vector embeddings abstraction layer and free/local embedders.

Provides:
- ``VectorStore`` ABC with universe-scoped filtering.
- ``InMemoryVectorStore`` with JSON persistence.
- ``QdrantVectorStore`` with deterministic UUID5 point IDs and ``query_points``
  support (with fallback to legacy ``search``).
- Free/local embedders: ``LocalHashEmbedder`` (zero-dependency offline),
  ``SentenceTransformerEmbedder`` (optional local dense model), and
  ``OpenAICompatibleEmbedder`` (Ollama, Gemini, OpenRouter, OpenAI, Custom).
"""
from __future__ import annotations

import hashlib
import json
import logging
import math
import re
import uuid
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from .llm import LLMConfig, LLMProvider, build_openai_client, resolve_llm_config

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Embedding helpers
# ---------------------------------------------------------------------------

def _cosine_similarity(a: List[float], b: List[float]) -> float:
    """Compute the cosine similarity between two vectors."""
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def _l2_normalize(vec: List[float]) -> List[float]:
    norm = math.sqrt(sum(x * x for x in vec))
    if norm == 0.0:
        return vec
    return [x / norm for x in vec]


def _deterministic_point_id(node_id: str) -> str:
    """Return a deterministic UUID5 string for a Qdrant point ID."""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, node_id))


# ---------------------------------------------------------------------------
# Built-in embedders (free/offline + OpenAI-compatible)
# ---------------------------------------------------------------------------

class LocalHashEmbedder:
    """
    Pure-Python, zero-dependency, deterministic feature-hashing embedder.

    Combines signed hashed word unigrams, word bigrams, and character 3-4 grams
    into an L2-normalized vector so semantic search works completely offline
    with zero API keys or model downloads.
    """

    def __init__(self, dim: int = 512) -> None:
        if dim <= 0:
            raise ValueError("dim must be a positive integer.")
        self.dim = dim

    def _add_feature(self, vec: List[float], feature: str, weight: float) -> None:
        digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
        val = int.from_bytes(digest, byteorder="big", signed=False)
        idx = val % self.dim
        sign = 1.0 if ((val >> 63) & 1) == 0 else -1.0
        vec[idx] += sign * weight

    def __call__(self, text: str) -> List[float]:
        vec = [0.0] * self.dim
        if not text:
            return vec
        tokens = re.findall(r"[a-z0-9]+", text.lower())
        if not tokens:
            return vec

        for tok in tokens:
            self._add_feature(vec, f"w:{tok}", 2.0)
            if len(tok) >= 3:
                padded = f"<{tok}>"
                for n in (3, 4):
                    for i in range(max(0, len(padded) - n + 1)):
                        self._add_feature(vec, f"c{n}:{padded[i : i + n]}", 0.75)

        for i in range(len(tokens) - 1):
            self._add_feature(vec, f"b:{tokens[i]}_{tokens[i + 1]}", 1.5)

        return _l2_normalize(vec)


class SentenceTransformerEmbedder:
    """
    Local dense embedder powered by ``sentence-transformers`` (optional extra).

    Install with: ``pip install animelore-graph[local-embeddings]``
    """

    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5") -> None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise ImportError(
                "sentence-transformers is not installed. "
                "Install it with: pip install sentence-transformers"
            ) from exc
        self.model_name = model_name
        self._model = SentenceTransformer(model_name)

    def __call__(self, text: str) -> List[float]:
        vec = self._model.encode(text, normalize_embeddings=True)
        return [float(x) for x in vec]


class OpenAICompatibleEmbedder:
    """
    Embedding callable backed by any OpenAI-compatible ``/embeddings`` endpoint.

    Works with free/local Ollama (``nomic-embed-text``), Google Gemini
    (``gemini-embedding-001``), OpenAI (``text-embedding-3-small``), or custom
    servers.
    """

    def __init__(
        self,
        config: Optional[LLMConfig] = None,
        model: Optional[str] = None,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        provider: Optional[LLMProvider | str] = None,
    ) -> None:
        self.config = config or resolve_llm_config(
            provider=provider,
            model=model,
            api_key=api_key,
            base_url=base_url,
        )
        self.model = model or self.config.effective_model("embedding")
        client = build_openai_client(self.config)
        if client is None:
            raise RuntimeError(
                f"Could not create embedding client for provider '{self.config.provider.value}'. "
                "Ensure 'openai' is installed and required API keys are set."
            )
        self._client: Any = client

    def __call__(self, text: str) -> List[float]:
        resp = self._client.embeddings.create(model=self.model, input=text)
        return list(resp.data[0].embedding)


def create_embedder(
    backend: str = "local",
    **kwargs: Any,
) -> Callable[[str], List[float]]:
    """
    Factory returning an embedding callable ``(text: str) -> List[float]``.

    Supported backends:
    - ``'local'`` (default): zero-dependency ``LocalHashEmbedder``.
    - ``'sentence-transformers'``: local dense model via ``sentence-transformers``.
    - ``'ollama'``, ``'gemini'``, ``'groq'``, ``'openrouter'``, ``'huggingface'``,
      ``'openai'``, ``'custom'``: ``OpenAICompatibleEmbedder``.
    """
    name = backend.lower()
    if name in {"local", "hash"}:
        return LocalHashEmbedder(**kwargs)
    if name in {"sentence-transformers", "sentence_transformers", "st"}:
        return SentenceTransformerEmbedder(**kwargs)
    if name in {"ollama", "gemini", "groq", "openrouter", "huggingface", "openai", "custom"}:
        return OpenAICompatibleEmbedder(provider=name, **kwargs)
    raise ValueError(
        f"Unknown embedder backend '{backend}'. Supported backends: "
        "'local', 'sentence-transformers', 'ollama', 'gemini', 'openai', 'custom'."
    )


# ---------------------------------------------------------------------------
# Abstract base
# ---------------------------------------------------------------------------

class VectorStore(ABC):
    """
    Abstract vector store interface.

    All implementations must provide ``upsert``, ``query``, and ``delete``
    methods. Node IDs must follow the ``universe::name`` convention so that
    universe-scoped filtering can be applied at query time.
    """

    @abstractmethod
    def upsert(
        self,
        node_id: str,
        vector: List[float],
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Insert or update a vector entry for *node_id*."""

    @abstractmethod
    def query(
        self,
        query_vector: List[float],
        top_k: int = 10,
        universe_filter: Optional[str] = None,
    ) -> List[Tuple[str, float]]:
        """
        Return the *top_k* most similar node IDs and their scores.
        """

    @abstractmethod
    def delete(self, node_id: str) -> None:
        """Remove the vector entry for *node_id*."""


# ---------------------------------------------------------------------------
# In-memory backend (default)
# ---------------------------------------------------------------------------

class InMemoryVectorStore(VectorStore):
    """
    Pure-Python in-memory vector store using cosine similarity with JSON persistence.
    """

    def __init__(self) -> None:
        # node_id → (vector, metadata)
        self._store: Dict[str, Tuple[List[float], Dict[str, Any]]] = {}

    def upsert(
        self,
        node_id: str,
        vector: List[float],
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        self._store[node_id] = (list(vector), dict(metadata or {}))
        logger.debug("Upserted vector for node %s", node_id)

    def query(
        self,
        query_vector: List[float],
        top_k: int = 10,
        universe_filter: Optional[str] = None,
    ) -> List[Tuple[str, float]]:
        scores: List[Tuple[str, float]] = []
        prefix = f"{universe_filter}::" if universe_filter else None

        for node_id, (vec, _meta) in self._store.items():
            if prefix and not node_id.startswith(prefix):
                continue
            sim = _cosine_similarity(query_vector, vec)
            scores.append((node_id, sim))

        scores.sort(key=lambda x: x[1], reverse=True)
        return scores[:top_k]

    def delete(self, node_id: str) -> None:
        self._store.pop(node_id, None)
        logger.debug("Deleted vector for node %s", node_id)

    def to_dict(self) -> Dict[str, Any]:
        """Serialise stored vectors and metadata to a JSON-compatible dict."""
        return {
            "entries": {
                node_id: {"vector": vec, "metadata": meta}
                for node_id, (vec, meta) in self._store.items()
            }
        }

    def save(self, path: str | Path) -> None:
        """Persist the vector store to JSON at *path*."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as fh:
            json.dump(self.to_dict(), fh, ensure_ascii=False)
        logger.info("Vector store saved to %s (%d entries)", path, len(self._store))

    @classmethod
    def load(cls, path: str | Path) -> "InMemoryVectorStore":
        """Load a previously saved ``InMemoryVectorStore`` from *path*."""
        path = Path(path)
        with path.open("r", encoding="utf-8") as fh:
            data = json.load(fh)
        store = cls()
        for node_id, entry in data.get("entries", {}).items():
            store.upsert(
                node_id,
                [float(x) for x in entry.get("vector", [])],
                metadata=entry.get("metadata") or {},
            )
        logger.info("Vector store loaded from %s (%d entries)", path, len(store))
        return store

    def __len__(self) -> int:
        return len(self._store)


# ---------------------------------------------------------------------------
# Qdrant backend (optional dependency)
# ---------------------------------------------------------------------------

try:
    from qdrant_client import QdrantClient
    from qdrant_client.http.models import (
        Distance,
        FieldCondition,
        Filter,
        MatchValue,
        PointStruct,
        VectorParams,
    )

    _QDRANT_AVAILABLE = True
except ImportError:
    _QDRANT_AVAILABLE = False


class QdrantVectorStore(VectorStore):
    """
    Qdrant-backed vector store.

    Uses deterministic UUID5 point IDs derived from ``node_id`` so restarts
    never duplicate points or break deletes, and supports both modern
    ``query_points()`` and legacy ``search()`` client APIs.
    """

    def __init__(
        self,
        url: str = "http://localhost:6333",
        collection_name: str = "animelore",
        vector_size: int = 1536,
    ) -> None:
        if not _QDRANT_AVAILABLE:
            raise ImportError(
                "qdrant-client is not installed. "
                "Install it with: pip install qdrant-client"
            )
        self._client = QdrantClient(url=url)
        self._collection = collection_name
        self._vector_size = vector_size
        self._ensure_collection()

    @staticmethod
    def _point_id(node_id: str) -> str:
        return _deterministic_point_id(node_id)

    def _ensure_collection(self) -> None:
        existing = {c.name for c in self._client.get_collections().collections}
        if self._collection not in existing:
            self._client.create_collection(
                collection_name=self._collection,
                vectors_config=VectorParams(
                    size=self._vector_size,
                    distance=Distance.COSINE,
                ),
            )
            logger.info("Created Qdrant collection '%s'", self._collection)

    def upsert(
        self,
        node_id: str,
        vector: List[float],
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        payload: Dict[str, Any] = {"node_id": node_id}
        if metadata:
            payload.update(metadata)
        universe = node_id.split("::")[0] if "::" in node_id else "unknown"
        payload["universe"] = universe

        point_id = self._point_id(node_id)
        self._client.upsert(
            collection_name=self._collection,
            points=[PointStruct(id=point_id, vector=vector, payload=payload)],
        )
        logger.debug("Upserted Qdrant point for node %s", node_id)

    def query(
        self,
        query_vector: List[float],
        top_k: int = 10,
        universe_filter: Optional[str] = None,
    ) -> List[Tuple[str, float]]:
        query_filter = None
        if universe_filter:
            query_filter = Filter(
                must=[
                    FieldCondition(
                        key="universe",
                        match=MatchValue(value=universe_filter),
                    )
                ]
            )
        if hasattr(self._client, "query_points"):
            response = self._client.query_points(
                collection_name=self._collection,
                query=query_vector,
                limit=top_k,
                query_filter=query_filter,
                with_payload=True,
            )
            points = getattr(response, "points", response)
        else:
            points = self._client.search(
                collection_name=self._collection,
                query_vector=query_vector,
                limit=top_k,
                query_filter=query_filter,
                with_payload=True,
            )
        return [(r.payload["node_id"], float(r.score)) for r in points if r.payload]

    def delete(self, node_id: str) -> None:
        point_id = self._point_id(node_id)
        self._client.delete(
            collection_name=self._collection,
            points_selector=[point_id],
        )
        logger.debug("Deleted Qdrant point for node %s", node_id)


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

def create_vector_store(backend: str = "memory", **kwargs: Any) -> VectorStore:
    """
    Factory that returns a ``VectorStore`` instance for the chosen backend.

    Parameters
    ----------
    backend:
        One of ``'memory'``, ``'qdrant'``.
    **kwargs:
        Passed to the backend constructor.
    """
    if backend == "memory":
        return InMemoryVectorStore()
    if backend == "qdrant":
        return QdrantVectorStore(**kwargs)
    raise ValueError(
        f"Unknown vector store backend '{backend}'. "
        "Supported backends: 'memory', 'qdrant'."
    )
