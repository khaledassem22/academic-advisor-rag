"""Run Windows OCR alone on real Student Guide pages. Run from backend/ on Windows."""
import logging, pathlib, re, sys, tempfile
root = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
import pymupdf
from rag.pdf_extractor import _run_windows_ocr_batch

logging.basicConfig(level=logging.WARNING)
if sys.platform != "win32":
    sys.exit("Windows only.")
doc = pymupdf.open(root / "data" / "pdfs" / "Student Guide.pdf")
count = lambda pattern, text: len(re.findall(pattern, text))
arabic_page = max(range(len(doc)), key=lambda i: count(r"[\u0600-\u06ff]", doc[i].get_text()))
report, ok = [], True
with tempfile.TemporaryDirectory() as tmp:
    for name, index, lang, pattern in [("English", 48, "en-US", r"[A-Za-z]{3,}"),
                                       ("Arabic", arabic_page, "ar-SA", r"[\u0600-\u06ff]{3,}")]:
        image = str(pathlib.Path(tmp) / f"{name}.png")
        doc[index].get_pixmap(dpi=220).save(image)
        text = _run_windows_ocr_batch([(image, lang)]).get(image, "")
        words = count(pattern, text)
        ok &= words >= 10
        print(name, "PASS" if words >= 10 else "FAIL", f"page {index + 1}: {words} words")
        report.append(f"=== {name}, page {index + 1} ===\n{text}\n")
(root / "ocr_check.txt").write_text("\n".join(report), encoding="utf-8")
print("Open ocr_check.txt to check the wording and Arabic word order.")
sys.exit(0 if ok else 1)
