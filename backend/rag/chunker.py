"""Token-aware recursive text chunking with page number preservation."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

from .config import RAGConfig, get_config
from .pdf_extractor import ExtractedPage
from .token_utils import estimate_tokens

DEFAULT_SEPARATORS: Tuple[str, ...] = (
    "\n\n",
    "\n",
    ". ",
    "؟ ",
    "! ",
    "؛ ",
    "، ",
    ", ",
    " ",
    "",
)


@dataclass(frozen=True)
class DocumentChunk:
    """A single chunk ready for embedding and vector storage."""

    content: str
    page_number: int
    chunk_index: int
    token_count: int
    metadata: Dict[str, Any] = field(default_factory=dict)


class TokenAwareRecursiveSplitter:
    """Recursively splits text on meaningful boundaries to respect a token budget."""

    def __init__(
        self,
        chunk_size_tokens: int = 600,
        chunk_overlap_tokens: int = 90,
        separators: Sequence[str] = DEFAULT_SEPARATORS,
    ) -> None:
        if chunk_size_tokens < 50:
            raise ValueError("chunk_size_tokens must be at least 50")
        if not 0 <= chunk_overlap_tokens < chunk_size_tokens:
            raise ValueError("chunk_overlap_tokens must be >= 0 and < chunk_size_tokens")
        self.chunk_size_tokens = chunk_size_tokens
        self.chunk_overlap_tokens = chunk_overlap_tokens
        self.separators = tuple(separators)

    def split_text(self, text: str) -> List[str]:
        """Split `text` into token-bounded chunks with configurable overlap."""
        text = text.strip()
        if not text:
            return []

        if estimate_tokens(text) <= self.chunk_size_tokens:
            return [text]

        atoms = self._recursive_split(text, self.separators)
        return self._merge_with_overlap(atoms)

    def _recursive_split(self, text: str, separators: Sequence[str]) -> List[str]:
        """Break `text` into pieces each <= `chunk_size_tokens` using `separators`."""
        if estimate_tokens(text) <= self.chunk_size_tokens:
            return [text]

        if not separators:
            # Character-level hard split as last resort
            step = max(20, int(self.chunk_size_tokens * 2.5))
            return [text[i : i + step] for i in range(0, len(text), step) if text[i : i + step].strip()]

        sep = separators[0]
        remaining = separators[1:]

        if sep == "":
            return self._recursive_split(text, ())

        if sep not in text:
            return self._recursive_split(text, remaining)

        raw_parts = text.split(sep)
        pieces: List[str] = []
        for idx, part in enumerate(raw_parts):
            candidate = part if idx == len(raw_parts) - 1 else (part + sep if sep.strip() else part)
            candidate = candidate.strip()
            if not candidate:
                continue
            if estimate_tokens(candidate) <= self.chunk_size_tokens:
                pieces.append(candidate)
            else:
                pieces.extend(self._recursive_split(candidate, remaining))
        return pieces

    def _merge_with_overlap(self, atoms: List[str]) -> List[str]:
        """Merge small atomic segments into chunks up to `chunk_size_tokens` with overlap."""
        chunks: List[str] = []
        current: List[str] = []
        current_tokens = 0

        for atom in atoms:
            atom_tokens = estimate_tokens(atom)
            joiner = "\n" if "\n" in atom or len(current) == 0 else " "
            projected = estimate_tokens("\n".join(current + [atom])) if current else atom_tokens

            if current and projected > self.chunk_size_tokens:
                chunk_text = "\n".join(current).strip()
                if chunk_text:
                    chunks.append(chunk_text)

                # Keep trailing segments up to overlap budget
                overlap_parts: List[str] = []
                overlap_tokens = 0
                for prev in reversed(current):
                    prev_tokens = estimate_tokens(prev)
                    if overlap_tokens + prev_tokens > self.chunk_overlap_tokens:
                        break
                    overlap_parts.insert(0, prev)
                    overlap_tokens += prev_tokens

                # Ensure progress even if a single atom plus overlap exceeds budget
                if overlap_parts and estimate_tokens("\n".join(overlap_parts + [atom])) <= self.chunk_size_tokens:
                    current = overlap_parts + [atom]
                else:
                    current = [atom]
                current_tokens = estimate_tokens("\n".join(current))
            else:
                current.append(atom)
                current_tokens += atom_tokens + (1 if joiner else 0)

        if current:
            tail = "\n".join(current).strip()
            if tail:
                chunks.append(tail)

        return chunks


def chunk_pages(
    pages: Sequence[ExtractedPage],
    document_name: str,
    config: Optional[RAGConfig] = None,
    chunk_size_tokens: Optional[int] = None,
    chunk_overlap_tokens: Optional[int] = None,
) -> List[DocumentChunk]:
    """Chunk extracted pages while strictly preserving each page's `page_number`."""
    cfg = config or get_config()
    size = chunk_size_tokens if chunk_size_tokens is not None else cfg.chunk_size_tokens
    overlap = chunk_overlap_tokens if chunk_overlap_tokens is not None else cfg.chunk_overlap_tokens

    splitter = TokenAwareRecursiveSplitter(
        chunk_size_tokens=size,
        chunk_overlap_tokens=overlap,
    )

    chunks: List[DocumentChunk] = []
    seen_contents: set[str] = set()
    chunk_idx = 0

    for page in pages:
        page_chunks = splitter.split_text(page.text)
        for text in page_chunks:
            normalized_key = " ".join(text.split())
            if not normalized_key or normalized_key in seen_contents:
                continue
            seen_contents.add(normalized_key)
            tok_count = estimate_tokens(text)
            chunks.append(
                DocumentChunk(
                    content=text,
                    page_number=page.page_number,
                    chunk_index=chunk_idx,
                    token_count=tok_count,
                    metadata={
                        "document_name": document_name,
                        "page_number": page.page_number,
                        "chunk_index": chunk_idx,
                        "token_count": tok_count,
                        "used_ocr": page.used_ocr,
                    },
                )
            )
            chunk_idx += 1

    return chunks
