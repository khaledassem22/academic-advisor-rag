"""Token estimation and context budget utilities (no LLM calls)."""

from __future__ import annotations

import math
from functools import lru_cache
from typing import Iterable, List

try:
    import tiktoken
except ImportError:  # pragma: no cover
    tiktoken = None  # type: ignore[assignment]


@lru_cache(maxsize=1)
def _get_encoding():
    if tiktoken is None:
        return None
    try:
        return tiktoken.get_encoding("cl100k_base")
    except Exception:  # pragma: no cover
        return None


def estimate_tokens(text: str) -> int:
    """Estimate the number of tokens in `text` for English, Arabic, or mixed text.

    Uses tiktoken (`cl100k_base`) when available and falls back to a character/word
    heuristic suitable for multilingual text.
    """
    if not text or not text.strip():
        return 0

    enc = _get_encoding()
    if enc is not None:
        return len(enc.encode(text, disallowed_special=()))

    # Heuristic fallback: Arabic tokens tend to be shorter per word (~2.8 chars/token),
    # English ~4 chars/token; blended ~3.2 chars/token.
    stripped = text.strip()
    return max(1, math.ceil(len(stripped) / 3.2))


def enforce_token_budget(items: Iterable[dict], max_tokens: int, text_key: str = "content") -> List[dict]:
    """Keep leading items whose cumulative token count fits within `max_tokens`.

    Always keeps at least the first item (truncated if necessary) when `max_tokens > 0`
    and `items` is non-empty, unless even a single item exceeds `max_tokens` — in which
    case it truncates cleanly to stay strictly within budget.
    """
    if max_tokens <= 0:
        return []

    selected: List[dict] = []
    used_tokens = 0

    for item in items:
        content = item.get(text_key, "")
        tokens = estimate_tokens(content)
        if used_tokens + tokens <= max_tokens:
            selected.append(item)
            used_tokens += tokens
        elif not selected:
            trimmed = truncate_to_token_budget(content, max_tokens)
            if trimmed:
                copy_item = dict(item)
                copy_item[text_key] = trimmed
                selected.append(copy_item)
            break
        else:
            break

    return selected


def truncate_to_token_budget(text: str, max_tokens: int) -> str:
    """Truncate `text` cleanly so `estimate_tokens(result) <= max_tokens`."""
    if max_tokens <= 0 or not text:
        return ""
    if estimate_tokens(text) <= max_tokens:
        return text

    enc = _get_encoding()
    if enc is not None:
        token_ids = enc.encode(text, disallowed_special=())[:max_tokens]
        return enc.decode(token_ids).rstrip()

    # Fallback binary search on character length
    lo, hi = 0, len(text)
    best = ""
    while lo <= hi:
        mid = (lo + hi) // 2
        candidate = text[:mid].rstrip()
        if estimate_tokens(candidate) <= max_tokens:
            best = candidate
            lo = mid + 1
        else:
            hi = mid - 1
    return best
