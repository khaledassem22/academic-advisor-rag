"""Text cleaning and preprocessing utilities for Arabic, English, and mixed academic PDFs."""

from __future__ import annotations

import re
import unicodedata

# Invisible bidirectional/zero-width control marks often injected by PDF/PowerPoint exports
_INVISIBLE_CHARS_RE = re.compile(r"[\u200b-\u200f\u202a-\u202e\u2066-\u2069\ufeff\u00ad]")
# Arabic tatweel / kashida elongation character
_TATWEEL_RE = re.compile(r"\u0640+")
# Non-breaking spaces and exotic spaces -> regular space
_SPACE_CHARS_RE = re.compile(r"[\u00a0\u1680\u2000-\u200a\u202f\u205f\u3000]")
# Collapse multiple horizontal spaces/tabs
_MULTI_SPACE_RE = re.compile(r"[ \t]{2,}")
# Collapse 3+ consecutive newlines into 2
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")
# Common Arabic PDF spacing artifact before isolated trailing letter (e.g. "الدراس ي" -> "الدراسي")
# Restricted carefully to common PDF glyph split cases where standalone 'ي' or 'ى' follows an Arabic word ending in non-connecting/broken form
_ARABIC_SPLIT_YA_RE = re.compile(r"([\u0621-\u064A]{2,})\s+([\u064A\u0649])(?=\s|$|[.,:؛،)()])")
# Standalone Arabic-Indic or Western digits line (often footer page numbers)
_PAGE_NUMBER_LINE_RE = re.compile(r"^\s*[\d\u0660-\u0669]{1,4}\s*$")
# Repeated TOC dot leaders (e.g. ".......................") -> single separator
_DOT_LEADERS_RE = re.compile(r"\.{4,}")


def normalize_unicode(text: str) -> str:
    """Normalize Unicode compatibility forms (fixes Arabic Presentation Forms-A/B)."""
    if not text:
        return ""
    return unicodedata.normalize("NFKC", text)


def clean_pdf_text(text: str, page_number: int | None = None) -> str:
    """Clean extracted PDF text while preserving Arabic/English structure and table rows.

    - Converts Arabic Presentation Forms to canonical Unicode via NFKC.
    - Strips invisible directional control characters and tatweel.
    - Normalizes spaces and excessive blank lines without destroying table row lines.
    - Strips redundant standalone page-number footer/header lines when detected.
    """
    if not text:
        return ""

    cleaned = text.replace("\r\n", "\n").replace("\r", "\n")
    cleaned = normalize_unicode(cleaned)
    cleaned = _INVISIBLE_CHARS_RE.sub("", cleaned)
    cleaned = _TATWEEL_RE.sub("", cleaned)
    cleaned = _SPACE_CHARS_RE.sub(" ", cleaned)
    cleaned = _DOT_LEADERS_RE.sub(" ... ", cleaned)

    lines = []
    for raw_line in cleaned.split("\n"):
        line = _MULTI_SPACE_RE.sub(" ", raw_line).strip()
        if not line:
            lines.append("")
            continue

        # Remove trailing/standalone page number lines (e.g. "47" or "4747")
        if _PAGE_NUMBER_LINE_RE.match(line):
            if page_number is not None:
                str_p = str(page_number)
                if line == str_p or line == str_p * 2:
                    continue
            elif len(line) <= 3:
                continue

        # Fix common PowerPoint/Acrobat Arabic isolated-ya glyph split (e.g. "الدراس ي" -> "الدراسي")
        # Skip if the second token is a valid single-char preposition? 'ي' and 'ى' are not standalone Arabic words.
        line = _ARABIC_SPLIT_YA_RE.sub(r"\1\2", line)
        lines.append(line)

    result = "\n".join(lines)
    result = _MULTI_NEWLINE_RE.sub("\n\n", result)
    return result.strip()


_ARABIC_DIACRITICS_RE = re.compile(r"[\u064b-\u065f\u0670]")
_SEARCH_TOKEN_RE = re.compile(r"[a-z0-9]+|[\u0621-\u064a]+")

_STOPWORDS = frozenset(
    {
        "ما", "هي", "هو", "هل", "في", "من", "الي", "على", "عن", "مع", "او", "و",
        "هذا", "هذه", "لهذه", "ذلك", "تلك", "كم", "عدد", "دخول", "ماده", "مادة",
        "what", "are", "is", "the", "a", "an", "for", "of", "to", "in", "on",
        "and", "or", "this", "that", "how", "many", "which", "do", "does",
    }
)

_ACADEMIC_SYNONYMS = {
    "متطلبات": ("prerequisite", "prerequisites", "requisites"),
    "متطلب": ("prerequisite", "prerequisites", "requisites"),
    "prerequisite": ("requisites", "متطلبات"),
    "prerequisites": ("requisites", "متطلبات"),
    "ساعات": ("credit", "hours", "cr"),
    "ساعه": ("credit", "hours", "cr"),
    "معتمده": ("credit", "hours", "cr"),
    "credit": ("ساعات", "معتمده"),
    "hours": ("ساعات", "معتمده"),
    "تخرج": ("graduation", "graduate", "project"),
    "graduation": ("تخرج", "مشروع"),
    "graduate": ("تخرج", "بكالوريوس"),
    "معدل": ("gpa", "cgpa", "sgpa"),
    "نقاط": ("gpa", "cgpa", "sgpa"),
    "مستوي": ("level",),
    "ثالث": ("300", "junior", "third"),
    "مواد": ("course", "courses", "مقررات"),
    "مقررات": ("course", "courses", "مواد"),
}


def normalize_for_search(text: str) -> str:
    """Normalize Arabic and English text for lexical matching (never modifies stored content)."""
    if not text:
        return ""
    norm = unicodedata.normalize("NFKC", text).lower()
    norm = _ARABIC_DIACRITICS_RE.sub("", norm)
    norm = norm.replace("أ", "ا").replace("إ", "ا").replace("آ", "ا")
    norm = norm.replace("ى", "ي").replace("ة", "ه")
    return norm


def _strip_arabic_prefix(tok: str) -> str:
    if len(tok) >= 4 and tok.startswith(("وال", "بال", "كال", "فال")):
        return tok[3:]
    if len(tok) >= 4 and tok.startswith(("ال", "لل")):
        return tok[2:]
    return tok


def extract_search_tokens(text: str, include_synonyms: bool = False) -> list[str]:
    """Extract normalized Arabic/English content tokens for hybrid retrieval."""
    norm = normalize_for_search(text)
    raw_tokens = _SEARCH_TOKEN_RE.findall(norm)
    tokens: list[str] = []
    seen: set[str] = set()

    for raw in raw_tokens:
        stripped = _strip_arabic_prefix(raw)
        if raw in _STOPWORDS or stripped in _STOPWORDS:
            continue
        if len(stripped) < 2:
            continue
        if stripped not in seen:
            seen.add(stripped)
            tokens.append(stripped)
        if include_synonyms:
            for syn in _ACADEMIC_SYNONYMS.get(stripped, ()):
                syn_norm = _strip_arabic_prefix(normalize_for_search(syn))
                if syn_norm and syn_norm not in seen:
                    seen.add(syn_norm)
                    tokens.append(syn_norm)
    return tokens


def compute_lexical_score(query: str, content: str) -> float:
    """Compute a bounded [0.0, 1.0] bilingual lexical relevance score."""
    direct_terms = extract_search_tokens(query, include_synonyms=False)
    if not direct_terms:
        return 0.0

    expanded_terms = extract_search_tokens(query, include_synonyms=True)
    content_norm = normalize_for_search(content)
    content_tokens = set(extract_search_tokens(content, include_synonyms=False))
    if not content_tokens:
        return 0.0

    direct_weights = [
        1.8 if re.search(r"[a-z0-9]", t) else 1.0
        for t in direct_terms
    ]
    total_weight = sum(direct_weights)
    matched_weight = sum(
        w for t, w in zip(direct_terms, direct_weights) if t in content_tokens
    )
    direct_coverage = matched_weight / total_weight if total_weight > 0 else 0.0

    synonym_only = [t for t in expanded_terms if t not in direct_terms]
    synonym_hits = sum(1 for t in synonym_only if t in content_tokens)
    synonym_bonus = 0.25 * (synonym_hits / len(synonym_only)) if synonym_only else 0.0

    # Multi-word contiguous phrase bonus (e.g. "deep learning", "machine learning", "المستوي الثالث")
    phrase_bonus = 0.0
    if len(direct_terms) >= 2:
        for i in range(len(direct_terms) - 1):
            bigram = f"{direct_terms[i]} {direct_terms[i + 1]}"
            if bigram in content_norm:
                phrase_bonus = 0.25
                break
        else:
            # Also check original normalized adjacent Arabic words with 'ال' intact
            q_raw = [t for t in _SEARCH_TOKEN_RE.findall(normalize_for_search(query)) if t not in _STOPWORDS]
            for i in range(len(q_raw) - 1):
                if f"{q_raw[i]} {q_raw[i + 1]}" in content_norm:
                    phrase_bonus = 0.25
                    break

    return min(1.0, 0.70 * direct_coverage + synonym_bonus + phrase_bonus)
