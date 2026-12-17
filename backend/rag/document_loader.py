"""Document discovery, file hashing, and department inference utilities."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Union

SUPPORTED_EXTENSIONS = {".pdf"}
KNOWN_DEPARTMENTS = {"AI", "CS"}
DEPARTMENT_ID_MAP = {
    1: "AI",
    2: "CS",
}


@dataclass(frozen=True)
class DiscoveredDocument:
    """Represents a PDF file discovered on disk with its content hash and department."""

    file_path: Path
    document_name: str
    file_hash: str
    department_id: Optional[str]


def compute_file_hash(file_path: Path, chunk_size: int = 65536) -> str:
    """Compute SHA-256 hex digest of a file for change detection."""
    hasher = hashlib.sha256()
    with open(file_path, "rb") as fh:
        while chunk := fh.read(chunk_size):
            hasher.update(chunk)
    return hasher.hexdigest()


def normalize_department_id(department_id: Optional[Union[int, str]]) -> Optional[str]:
    """Normalize integer or string department IDs (1/'ai' -> 'AI', 2/'cs' -> 'CS', None -> None)."""
    if department_id is None:
        return None
    if isinstance(department_id, bool):
        raise ValueError("department_id cannot be a boolean")
    if isinstance(department_id, int):
        if department_id <= 0:
            return None
        return DEPARTMENT_ID_MAP.get(department_id, str(department_id))

    normalized = department_id.strip().upper()
    if not normalized or normalized in {"NULL", "NONE", "SHARED", "ALL", "0"}:
        return None
    if normalized.isdigit():
        num = int(normalized)
        return DEPARTMENT_ID_MAP.get(num, normalized)
    aliases = {
        "ARTIFICIAL INTELLIGENCE": "AI",
        "COMPUTER SCIENCE": "CS",
        "CSC": "CS",
    }
    return aliases.get(normalized, normalized)


def infer_department_from_path(file_path: Path, root_dir: Optional[Path] = None) -> Optional[str]:
    """Infer department_id from a subdirectory name (e.g., data/pdfs/ai/plan.pdf -> 'AI').

    Top-level files directly under `root_dir` default to `None` (shared document).
    """
    if root_dir is None:
        return None
    try:
        rel = file_path.resolve().relative_to(root_dir.resolve())
    except ValueError:
        return None

    if len(rel.parts) > 1:
        parent_folder = rel.parts[0].strip().upper()
        if parent_folder in KNOWN_DEPARTMENTS:
            return parent_folder
        if parent_folder in {"SHARED", "COMMON", "GENERAL"}:
            return None
        return parent_folder
    return None


def load_pdf_metadata(
    file_path: str | Path,
    department_id: Optional[Union[int, str]] = None,
    root_dir: Optional[Path] = None,
) -> DiscoveredDocument:
    """Validate a PDF file path and return its DiscoveredDocument metadata."""
    path = Path(file_path).resolve()
    if not path.exists():
        raise FileNotFoundError(f"PDF file not found: {path}")
    if not path.is_file():
        raise ValueError(f"Expected a file path, got directory: {path}")
    if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"Unsupported file extension '{path.suffix}' for {path.name}; only PDF is supported.")

    dept = normalize_department_id(department_id)
    if dept is None and department_id is None and root_dir is not None:
        dept = infer_department_from_path(path, root_dir=root_dir)

    return DiscoveredDocument(
        file_path=path,
        document_name=path.name,
        file_hash=compute_file_hash(path),
        department_id=dept,
    )


def discover_pdfs(directory_path: str | Path) -> List[DiscoveredDocument]:
    """Recursively discover all supported PDF files in `directory_path`."""
    root = Path(directory_path).resolve()
    if not root.exists():
        raise FileNotFoundError(f"PDF directory not found: {root}")
    if not root.is_dir():
        raise ValueError(f"Expected a directory path, got file: {root}")

    docs: List[DiscoveredDocument] = []
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS:
            docs.append(load_pdf_metadata(path, department_id=None, root_dir=root))
    return docs
