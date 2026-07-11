from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Tuple

from ums_raw.utils import chunk_text, extract_csv_text, extract_docx_text, extract_html_text, extract_json_text, extract_pdf_text, normalize_text, romanize_text, best_language


def extract_document_text(path: str | Path) -> Tuple[str, List[Tuple[int, str]], Optional[str]]:
    file_path = Path(path)
    suffix = file_path.suffix.lower()
    if suffix in {".txt", ".md"}:
        content = file_path.read_text(encoding="utf-8", errors="ignore")
        return content, [(-1, content)], suffix
    if suffix == ".pdf":
        pages = extract_pdf_text(file_path)
        text = "\n".join(page_text for _, page_text in pages)
        return text, pages, "pdf"
    if suffix == ".docx":
        content = extract_docx_text(file_path)
        return content, [(-1, content)], "docx"
    if suffix == ".html":
        content = extract_html_text(file_path)
        return content, [(-1, content)], "html"
    if suffix == ".csv":
        content = extract_csv_text(file_path)
        return content, [(-1, content)], "csv"
    if suffix == ".json":
        content = extract_json_text(file_path)
        return content, [(-1, content)], "json"
    raise ValueError(f"Unsupported document: {file_path}")


def chunk_document_text(file_path: str, media_type: str, source_type: str, pages: List[Tuple[int, str]]) -> List[dict]:
    records: List[dict] = []
    for page_no, page_text in pages:
        page_text = normalize_text(page_text)
        for idx, chunk in enumerate(chunk_text(page_text), start=1):
            record = {
                "file_path": str(file_path),
                "media_type": media_type,
                "source_type": source_type,
                "page_number": page_no if page_no != -1 else None,
                "chunk_number": idx,
                "text": chunk,
                "normalized_text": normalize_text(chunk),
                "translated_text": "",
                "romanized_text": romanize_text(chunk),
                "ocr_language": None,
                "transcript_language": best_language(chunk),
            }
            records.append(record)
    return records
