"""Context retrieval pipeline with department filtering, deduplication, and token budgeting."""

from __future__ import annotations

import re
from dataclasses import replace
from typing import Any, Dict, List, Optional, Union

from .config import RAGConfig, get_config
from .embeddings import embed_query
from .text_cleaner import compute_lexical_score
from .token_utils import enforce_token_budget
from .vector_store import BaseVectorStore, StoredSearchHit, get_vector_store

_WORD_SPLIT_RE = re.compile(r"\w+")


def _token_set(text: str) -> set[str]:
    return set(_WORD_SPLIT_RE.findall(text.lower()))


def _is_near_duplicate(candidate: str, accepted_texts: List[str], jaccard_threshold: float = 0.85) -> bool:
    norm_cand = " ".join(candidate.split()).lower()
    cand_tokens = _token_set(norm_cand)

    for prev in accepted_texts:
        norm_prev = " ".join(prev.split()).lower()
        if norm_cand == norm_prev:
            return True
        if not cand_tokens:
            continue
        prev_tokens = _token_set(norm_prev)
        if not prev_tokens:
            continue
        union_size = len(cand_tokens | prev_tokens)
        if union_size > 0 and (len(cand_tokens & prev_tokens) / union_size) >= jaccard_threshold:
            return True
    return False


def _deduplicate_hits(hits: List[StoredSearchHit]) -> List[StoredSearchHit]:
    unique: List[StoredSearchHit] = []
    accepted_texts: List[str] = []
    for hit in hits:
        if not _is_near_duplicate(hit.content, accepted_texts):
            unique.append(hit)
            accepted_texts.append(hit.content)
    return unique


def retrieve_context(
    question: str,
    department_id: Optional[Union[int, str]] = None,
    top_k: int = 3,
    *,
    similarity_threshold: Optional[float] = None,
    max_tokens: Optional[int] = None,
    config: Optional[RAGConfig] = None,
    vector_store: Optional[BaseVectorStore] = None,
) -> List[Dict[str, Any]]:
    """Retrieve the most relevant academic context chunks for a student's question.

    Combines dense semantic vector search with Arabic/English lexical matching,
    filters to chunks belonging to `department_id` (int or str) plus shared (`NULL`)
    chunks, removes duplicates/overlapping results, applies the similarity threshold,
    and enforces the maximum context token budget. Returns structured metadata only
    (no LLM calls or generated answers).
    """
    if not question or not question.strip():
        raise ValueError("question must be a non-empty string")

    cfg = config or get_config()
    k = cfg.top_k if top_k is None else top_k
    if k < 1:
        raise ValueError("top_k must be >= 1")

    store = vector_store or get_vector_store(cfg)
    threshold = cfg.similarity_threshold if similarity_threshold is None else similarity_threshold
    token_budget = cfg.max_context_tokens if max_tokens is None else max_tokens

    clean_q = question.strip()
    query_vec = embed_query(clean_q, config=cfg)

    # Fetch candidate pools from both dense semantic search and lexical search
    candidate_k = max(k * 8, 30)
    dense_hits = store.similarity_search(
        query_embedding=query_vec,
        department_id=department_id,
        top_k=candidate_k,
    )
    lexical_hits = store.keyword_search(
        query_text=clean_q,
        query_embedding=query_vec,
        department_id=department_id,
        top_k=candidate_k,
    )

    merged_by_id: Dict[str, StoredSearchHit] = {}
    for hit in dense_hits:
        merged_by_id[hit.id] = hit
    for hit in lexical_hits:
        if hit.id not in merged_by_id:
            merged_by_id[hit.id] = hit

    rescored: List[StoredSearchHit] = []
    for hit in merged_by_id.values():
        dense_score = float(hit.similarity_score)
        lex_score = compute_lexical_score(clean_q, hit.content)
        hybrid_score = max(dense_score, 0.55 * max(0.0, dense_score) + 0.45 * lex_score)
        rescored.append(replace(hit, similarity_score=min(1.0, hybrid_score)))

    rescored.sort(key=lambda h: h.similarity_score, reverse=True)
    filtered = [h for h in rescored if h.similarity_score >= threshold]
    deduped = _deduplicate_hits(filtered)[:k]

    formatted = [
        {
            "content": hit.content,
            "document_name": hit.document_name,
            "page_number": hit.page_number,
            "chunk_index": hit.chunk_index,
            "similarity_score": round(float(hit.similarity_score), 4),
        }
        for hit in deduped
    ]

    return enforce_token_budget(formatted, max_tokens=token_budget, text_key="content")
