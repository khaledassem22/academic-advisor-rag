"""Lightweight multilingual embedding generation (Arabic + English, no LLM)."""

from __future__ import annotations

from functools import lru_cache
from typing import List, Optional, Sequence

import numpy as np

from .config import RAGConfig, get_config


def _l2_normalize(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms = np.where(norms == 0.0, 1.0, norms)
    return (vectors / norms).astype(np.float32)


class EmbeddingModel:
    """Configurable multilingual embedding wrapper supporting FastEmbed (ONNX) and SentenceTransformers."""

    def __init__(self, model_name: str, backend: str = "auto") -> None:
        self.model_name = model_name
        self.backend = self._resolve_backend(backend)
        self._model = self._load_model()
        self._uses_e5_prefix = "e5" in self.model_name.lower()

    @staticmethod
    def _resolve_backend(backend: str) -> str:
        req = backend.strip().lower()
        if req == "fastembed":
            return "fastembed"
        if req in {"sentence_transformers", "sentence-transformers", "st"}:
            return "sentence_transformers"
        if req != "auto":
            raise ValueError(f"Unsupported embedding backend: {backend}")

        try:
            import fastembed  # noqa: F401

            return "fastembed"
        except ImportError:
            try:
                import sentence_transformers  # noqa: F401

                return "sentence_transformers"
            except ImportError as exc:
                raise ImportError(
                    "Neither 'fastembed' nor 'sentence-transformers' is installed. "
                    "Install fastembed (recommended lightweight ONNX runtime) or sentence-transformers."
                ) from exc

    def _load_model(self):
        if self.backend == "fastembed":
            from fastembed import TextEmbedding

            return TextEmbedding(model_name=self.model_name)

        from sentence_transformers import SentenceTransformer

        return SentenceTransformer(self.model_name)

    def _format_texts(self, texts: Sequence[str], prefix: str) -> List[str]:
        if not self._uses_e5_prefix:
            return [t.strip() for t in texts]
        return [f"{prefix}: {t.strip()}" for t in texts]

    def embed_documents(self, texts: Sequence[str], batch_size: int = 32) -> np.ndarray:
        """Generate L2-normalized embeddings for document chunks."""
        if not texts:
            return np.zeros((0, 0), dtype=np.float32)
        formatted = self._format_texts(texts, "passage")
        return self._encode(formatted, batch_size=batch_size)

    def embed_query(self, query: str) -> np.ndarray:
        """Generate an L2-normalized 1D embedding vector for a search query."""
        formatted = self._format_texts([query], "query")
        return self._encode(formatted, batch_size=1)[0]

    def _encode(self, texts: List[str], batch_size: int) -> np.ndarray:
        if self.backend == "fastembed":
            vecs = list(self._model.embed(texts, batch_size=batch_size))
            arr = np.asarray(vecs, dtype=np.float32)
        else:
            arr = np.asarray(
                self._model.encode(texts, batch_size=batch_size, normalize_embeddings=True),
                dtype=np.float32,
            )
        return _l2_normalize(arr)


@lru_cache(maxsize=4)
def get_embedding_model(
    model_name: Optional[str] = None,
    backend: Optional[str] = None,
) -> EmbeddingModel:
    """Return a cached EmbeddingModel instance configured from settings or overrides."""
    cfg = get_config()
    resolved_name = model_name or cfg.embedding_model_name
    resolved_backend = backend or cfg.embedding_backend
    return EmbeddingModel(model_name=resolved_name, backend=resolved_backend)


def embed_texts(texts: Sequence[str], config: Optional[RAGConfig] = None) -> np.ndarray:
    """Convenience helper to embed a sequence of passage texts."""
    cfg = config or get_config()
    model = get_embedding_model(cfg.embedding_model_name, cfg.embedding_backend)
    return model.embed_documents(texts)


def embed_query(query: str, config: Optional[RAGConfig] = None) -> np.ndarray:
    """Convenience helper to embed a single student question."""
    cfg = config or get_config()
    model = get_embedding_model(cfg.embedding_model_name, cfg.embedding_backend)
    return model.embed_query(query)
