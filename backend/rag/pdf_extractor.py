"""PDF text and table extraction with optional Windows WinRT OCR for image-based tables."""

from __future__ import annotations

import hashlib
import io
import codecs
import json
import logging
import os
import re
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pymupdf
import pypdf
from PIL import Image

from .config import RAGConfig, get_config
from .text_cleaner import clean_pdf_text

# Common course-code and header OCR confusion fixes (e.g., "A1424" -> "AI424", "B10421" -> "BIO421")
_CODE_AI_DIGIT_RE = re.compile(r"\bA1\s*(\d{2,3})\b")
_CODE_AI_PAREN_RE = re.compile(r"\bA1\s*(\((?:I|II|1|2|3)\))")
_CODE_BIO_DIGIT_RE = re.compile(r"\bB10\s*(\d{2,3})\b")
_CODE_PREFIX_RE = re.compile(
    r"\b(GEN|BAS|CSC|BIOE|BIO|SECE|SEC|AIE|AI|CS)\s*([0-9OI]{2,3}|XX)\b",
    re.IGNORECASE,
)
_OCR_HEADER_FIXES = (
    (re.compile(r"\bRe\s+uisites\b", re.IGNORECASE), "Requisites"),
    (re.compile(r"\bCredit\s+Ilours\b", re.IGNORECASE), "Credit Hours"),
)
_ARABIC_CHARS_RE = re.compile(r"[\u0600-\u06FF]")


logger = logging.getLogger(__name__)

@dataclass(frozen=True)
class ExtractedPage:
    """Extracted and cleaned content for a single PDF page."""

    page_number: int
    text: str
    used_ocr: bool = False


def _normalize_course_codes(text: str) -> str:
    """Fix deterministic OCR confusions in academic course codes and table headers."""
    text = _CODE_AI_DIGIT_RE.sub(r"AI\1", text)
    text = _CODE_AI_PAREN_RE.sub(r"AI \1", text)
    text = _CODE_BIO_DIGIT_RE.sub(r"BIO\1", text)
    for pattern, repl in _OCR_HEADER_FIXES:
        text = pattern.sub(repl, text)

    def _fix_code(match: re.Match[str]) -> str:
        prefix = match.group(1).upper()
        suffix = match.group(2).upper()
        if suffix != "XX":
            suffix = suffix.replace("O", "0").replace("I", "1")
        return f"{prefix}{suffix}"

    return _CODE_PREFIX_RE.sub(_fix_code, text)


def _table_to_text(table_data: List[List[Optional[str]]]) -> str:
    """Format a PyMuPDF extracted table matrix into readable pipe-delimited rows."""
    lines: List[str] = []
    for row in table_data:
        cells = [(c or "").replace("\n", " ").strip() for c in row]
        if any(cells):
            lines.append(" | ".join(cells))
    return "\n".join(lines)


def _find_repeated_image_xrefs(doc: pymupdf.Document) -> set[int]:
    """Identify logos/watermarks repeated across many pages so OCR skips them."""
    if len(doc) <= 3:
        return set()
    xref_counts: Dict[int, int] = {}
    for page in doc:
        seen_on_page = set()
        for info in page.get_image_info(xrefs=True):
            xref = info.get("xref", 0)
            if xref and xref not in seen_on_page:
                seen_on_page.add(xref)
                xref_counts[xref] = xref_counts.get(xref, 0) + 1
    threshold = max(3, len(doc) // 3)
    return {xref for xref, count in xref_counts.items() if count >= threshold}


def _extract_native_page_text(
    pypdf_page: Optional[pypdf.PageObject],
    pymupdf_page: pymupdf.Page,
) -> str:
    """Extract native text cleanly (preferring pypdf for Arabic ToUnicode order) plus vector tables."""
    raw_text = ""
    if pypdf_page is not None:
        try:
            raw_text = pypdf_page.extract_text() or ""
        except Exception:
            raw_text = ""
    if not raw_text.strip():
        raw_text = pymupdf_page.get_text("text") or ""

    table_blocks: List[str] = []
    try:
        tables = pymupdf_page.find_tables()
        for tbl in tables:
            data = tbl.extract()
            if data and len(data) >= 2:
                formatted = _table_to_text(data)
                if formatted:
                    table_blocks.append(formatted)
    except Exception:
        pass

    if not table_blocks:
        return raw_text

    return f"{raw_text.strip()}\n\n" + "\n\n".join(table_blocks)


def _run_windows_ocr_batch(tasks: List[Tuple[str, str]]) -> Dict[str, str]:
    """Run Windows WinRT OCR on a batch of `(image_path, lang_tag)` tasks in one process.

    Returns a mapping `{image_path: reconstructed_text}`. Falls back to `{}` on
    non-Windows systems or if WinRT OCR is unavailable.
    """
    if not tasks or sys.platform != "win32":
        return {}

    ps_script = r"""
param([string]$ManifestPath, [string]$OutputPath)
$ErrorActionPreference = "Stop"
Add-Type -AssemblyName System.Runtime.WindowsRuntime
$null = [Windows.Storage.StorageFile, Windows.Storage, ContentType=WindowsRuntime]
$null = [Windows.Graphics.Imaging.BitmapDecoder, Windows.Graphics, ContentType=WindowsRuntime]
$null = [Windows.Graphics.Imaging.SoftwareBitmap, Windows.Graphics, ContentType=WindowsRuntime]
$null = [Windows.Media.Ocr.OcrEngine, Windows.Foundation, ContentType=WindowsRuntime]
$null = [Windows.Media.Ocr.OcrResult, Windows.Foundation, ContentType=WindowsRuntime]
$null = [Windows.Globalization.Language, Windows.Globalization, ContentType=WindowsRuntime]

$asTaskGeneric = ([System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object {
    $_.Name -eq "AsTask" -and $_.GetParameters().Count -eq 1 -and $_.IsGenericMethodDefinition -and $_.GetParameters()[0].ParameterType.Name -like "IAsyncOperation*"
})[0]

function Await($op, $type) {
    $t = $asTaskGeneric.MakeGenericMethod($type).Invoke($null, @($op))
    $t.Wait()
    return $t.Result
}

$engines = @{}
$items = Get-Content -Path $ManifestPath -Raw -Encoding UTF8 | ConvertFrom-Json
$results = @{}

foreach ($item in $items) {
    $lang = $item.lang
    if (-not $engines.ContainsKey($lang)) {
        $engines[$lang] = [Windows.Media.Ocr.OcrEngine]::TryCreateFromLanguage([Windows.Globalization.Language]::new($lang))
    }
    $eng = $engines[$lang]
    if ($null -eq $eng) {
        [Console]::Error.WriteLine("OCR language not installed: $lang")
        $results[$item.path] = ""
        continue
    }

    $sf = Await ([Windows.Storage.StorageFile]::GetFileFromPathAsync($item.path)) ([Windows.Storage.StorageFile])
    $stream = Await ($sf.OpenAsync([Windows.Storage.FileAccessMode]::Read)) ([Windows.Storage.Streams.IRandomAccessStream])
    try {
        $dec = Await ([Windows.Graphics.Imaging.BitmapDecoder]::CreateAsync($stream)) ([Windows.Graphics.Imaging.BitmapDecoder])
        $bmp = Await ($dec.GetSoftwareBitmapAsync()) ([Windows.Graphics.Imaging.SoftwareBitmap])
        $res = Await ($eng.RecognizeAsync($bmp)) ([Windows.Media.Ocr.OcrResult])

        $allWords = @()
        foreach ($line in $res.Lines) {
            foreach ($w in $line.Words) {
                $allWords += [PSCustomObject]@{
                    Text = $w.Text
                    X = [double]$w.BoundingRect.X
                    Y = [double]$w.BoundingRect.Y
                    H = [double]$w.BoundingRect.Height
                }
            }
        }

        $sorted = $allWords | Sort-Object Y, X
        $rows = @()
        foreach ($w in $sorted) {
            $placed = $false
            for ($i = $rows.Count - 1; $i -ge 0; $i--) {
                $rowY = ($rows[$i] | Measure-Object -Property Y -Average).Average
                $tol = [Math]::Max(12, $w.H * 0.65)
                if ([Math]::Abs($w.Y - $rowY) -le $tol) {
                    $rows[$i] += $w
                    $placed = $true
                    break
                }
            }
            if (-not $placed) { $rows += ,@($w) }
        }

        $outLines = @()
        foreach ($r in $rows) {
            $ordered = if ($lang -like "ar*") { $r | Sort-Object X -Descending } else { $r | Sort-Object X }
            $outLines += (($ordered | ForEach-Object { $_.Text }) -join " ")
        }
        $results[$item.path] = ($outLines -join "`n")
    }
    finally {
        $stream.Dispose()
    }
}

# Never send OCR text through the console: its code page cannot be relied on.
$json = $results | ConvertTo-Json -Depth 4
[System.IO.File]::WriteAllText($OutputPath, $json, (New-Object System.Text.UTF8Encoding($false)))
"""

    with tempfile.TemporaryDirectory(prefix="rag_ocr_") as tmp_dir:
        tmp_path = Path(tmp_dir)
        manifest_path = tmp_path / "manifest.json"
        ps_path = tmp_path / "run_ocr.ps1"
        out_path = tmp_path / "result.json"

        payload = [{"path": img_path, "lang": lang} for img_path, lang in tasks]
        manifest_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        ps_path.write_text(ps_script, encoding="utf-8")

        try:
            # Bytes, not text: decoding can then never crash the reader thread
            proc = subprocess.run(
                [
                    "powershell", "-NoProfile", "-NonInteractive",
                    "-ExecutionPolicy", "Bypass",
                    "-File", str(ps_path),
                    "-ManifestPath", str(manifest_path),
                    "-OutputPath", str(out_path),
                ],
                capture_output=True,
                timeout=180,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            logger.warning("Windows OCR could not run: %s", exc)
            return {}

        messages = _decode_console(proc.stderr) or _decode_console(proc.stdout)
        if proc.returncode != 0 or not out_path.is_file():
            logger.warning("Windows OCR failed (exit %s): %s", proc.returncode, messages[:2000])
            return {}
        if messages:
            logger.warning("Windows OCR messages: %s", messages[:2000])

        try:
            parsed = json.loads(out_path.read_text(encoding="utf-8-sig"))
            return {str(k): str(v) for k, v in parsed.items()}
        except (ValueError, AttributeError) as exc:
            logger.warning("Windows OCR returned unreadable results: %s", exc)
            return {}


def _decode_console(data: Optional[bytes]) -> str:
    """Decode PowerShell console bytes for log messages only."""
    if not data:
        return ""
    try:
        return data.decode("utf-8").strip()
    except UnicodeDecodeError:
        encoding = "oem" if hasattr(codecs, "oem_decode") else "latin-1"
        return data.decode(encoding, errors="replace").strip()


def _guess_ocr_language(native_text: str) -> str:
    """Select OCR language for embedded table images on a page.

    Course study-plan tables (containing 'الخطة الدراسية' / 'مواد اختيارية' /
    'Course' headers) are rendered in English even when the slide title is Arabic,
    whereas GPA/grade definition tables on pages with 'نقاط' or 'تقدير' are bilingual
    Arabic-dominant tables.
    """
    if any(kw in native_text for kw in ("معدل النقاط", "التقدير", "المدلول")):
        return "ar-SA"
    if any(kw in native_text for kw in ("الخطة الدراسية", "مواد اختيارية", "اختيارية")):
        return "en-US"
    if _ARABIC_CHARS_RE.search(native_text) and len(re.findall(r"[A-Za-z]{3,}", native_text)) < 3:
        return "ar-SA"
    return "en-US"


def extract_pdf_pages(file_path: str | Path, config: Optional[RAGConfig] = None) -> List[ExtractedPage]:
    """Extract cleaned text per page from a PDF, preserving exact 1-based page numbers.

    Combines native PyMuPDF text/table extraction with batch WinRT OCR for embedded
    raster table images when native text is sparse or large content images are present.
    """
    cfg = config or get_config()
    path = Path(file_path).resolve()
    if not path.exists():
        raise FileNotFoundError(f"PDF file not found: {path}")

    doc = pymupdf.open(str(path))
    pypdf_reader = pypdf.PdfReader(str(path))
    try:
        repeated_xrefs = _find_repeated_image_xrefs(doc)
        native_texts: Dict[int, str] = {}
        ocr_candidates: Dict[int, List[Tuple[int, bytes, str]]] = {}

        for page_idx, page in enumerate(doc):
            page_num = page_idx + 1
            pypdf_page = pypdf_reader.pages[page_idx] if page_idx < len(pypdf_reader.pages) else None
            native = _extract_native_page_text(pypdf_page, page)
            native_texts[page_num] = native

            if not cfg.enable_ocr:
                continue

            # Identify large non-repeated embedded images (typical for table screenshots)
            seen_hashes: set[str] = set()
            page_imgs: List[Tuple[int, bytes, str]] = []
            for info in page.get_image_info(xrefs=True):
                xref = info.get("xref", 0)
                w, h = info.get("width", 0), info.get("height", 0)
                if not xref or xref in repeated_xrefs:
                    continue
                if w < 300 or h < 140:
                    continue
                # Skip background slides covering nearly full slide without table-like ratio
                # unless native text is very sparse
                if len(native.strip()) >= cfg.ocr_min_text_chars and w == 864 and h == 605:
                    continue

                extracted = doc.extract_image(xref)
                img_bytes = extracted.get("image")
                if not img_bytes:
                    continue
                digest = hashlib.md5(img_bytes).hexdigest()
                if digest in seen_hashes:
                    continue
                seen_hashes.add(digest)
                page_imgs.append((xref, img_bytes, _guess_ocr_language(native)))

            if page_imgs:
                ocr_candidates[page_num] = page_imgs
            elif len(native.strip()) < 30 and len(page.get_images()) > 0:
                # Full-page scan fallback when page has almost no native text
                pix = page.get_pixmap(dpi=cfg.ocr_dpi)
                ocr_candidates[page_num] = [(0, pix.tobytes("png"), _guess_ocr_language(native))]

        # Run OCR in a single batch if there are candidate images
        ocr_texts_by_page: Dict[int, str] = {}
        if ocr_candidates:
            with tempfile.TemporaryDirectory(prefix="rag_pdf_imgs_") as img_dir:
                img_root = Path(img_dir)
                tasks: List[Tuple[str, str]] = []
                path_to_page: Dict[str, int] = {}

                for page_num, img_list in ocr_candidates.items():
                    for idx, (xref, img_bytes, lang) in enumerate(img_list):
                        out_path = img_root / f"p{page_num}_{idx}_{xref}.png"
                        with Image.open(io.BytesIO(img_bytes)) as im:
                            rgb = im.convert("RGB")
                            scale = 3 if rgb.width < 1200 else 2
                            upscaled = rgb.resize((rgb.width * scale, rgb.height * scale), Image.Resampling.LANCZOS)
                            upscaled.save(out_path, format="PNG")
                        str_path = str(out_path)
                        tasks.append((str_path, lang))
                        path_to_page[str_path] = page_num

                ocr_results = _run_windows_ocr_batch(tasks)
                grouped: Dict[int, List[str]] = {}
                for img_path, ocr_txt in ocr_results.items():
                    if ocr_txt.strip():
                        pnum = path_to_page[img_path]
                        grouped.setdefault(pnum, []).append(_normalize_course_codes(ocr_txt))

                for pnum, parts in grouped.items():
                    ocr_texts_by_page[pnum] = "\n".join(parts)

        extracted_pages: List[ExtractedPage] = []
        for page_num in range(1, len(doc) + 1):
            native = native_texts.get(page_num, "")
            ocr_part = ocr_texts_by_page.get(page_num, "")
            combined = f"{native.strip()}\n\n{ocr_part.strip()}".strip() if ocr_part else native
            cleaned = clean_pdf_text(combined, page_number=page_num)
            if cleaned:
                extracted_pages.append(
                    ExtractedPage(
                        page_number=page_num,
                        text=cleaned,
                        used_ocr=bool(ocr_part),
                    )
                )

        return extracted_pages
    finally:
        doc.close()
