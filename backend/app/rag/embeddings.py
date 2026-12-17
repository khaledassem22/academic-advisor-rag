"""Embeddings.   >>> OWNER: RAG teammate <<<

The DB column is vector(384), so every provider MUST return 384-dim vectors.
Providers (set EMBEDDING_PROVIDER in .env):
  * "hash"                  - dev only. Deterministic bag-of-words hashing. Works offline,
                              gives rough keyword matching, NOT semantic search.
  * "sentence-transformers" - real model (default: multilingual MiniLM, 384 dims, handles Arabic).
                              `pip install sentence-transformers`
Documents and queries MUST be embedded with the same provider/model. If you switch
provider, re-index every document (POST /admin/documents/{id}/reindex).
"""
import hashlib
import math
import re
from functools import lru_cache

from ..config import get_settings
from ..models import EMBEDDING_DIM

_TOKEN = re.compile(r"\w+", re.UNICODE)


def _hash_embed(text: str) -> list[float]:
    vec = [0.0] * EMBEDDING_DIM
    for tok in _TOKEN.findall(text.lower()):
        h = int.from_bytes(hashlib.md5(tok.encode("utf-8")).digest()[:8], "big")
        vec[h % EMBEDDING_DIM] += 1.0 if (h >> 63) & 1 else -1.0
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


@lru_cache
def _st_model():
    from sentence_transformers import SentenceTransformer  # lazy import

    model = SentenceTransformer(get_settings().embedding_model)
    dim = model.get_sentence_embedding_dimension()
    if dim != EMBEDDING_DIM:
        raise RuntimeError(f"Model outputs {dim} dims but the DB column is vector({EMBEDDING_DIM}).")
    return model


def embed_texts(texts: list[str]) -> list[list[float]]:
    provider = get_settings().embedding_provider
    if provider == "hash":
        return [_hash_embed(t) for t in texts]
    if provider == "rag":
        from rag.embeddings import embed_texts as shared_embed

        return shared_embed(texts).tolist()
    if provider == "sentence-transformers":
        return _st_model().encode(texts, normalize_embeddings=True, batch_size=32).tolist()
    raise RuntimeError(f"Unknown EMBEDDING_PROVIDER '{provider}'")


def embed_query(text: str) -> list[float]:
    return embed_texts([text])[0]
