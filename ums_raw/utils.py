from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
from bs4 import BeautifulSoup
from docx import Document as DocxDocument
from langdetect import detect as detect_language
from pypdf import PdfReader
from unidecode import unidecode

from ums_raw.config import SUPPORTED_AUDIO_EXTS, SUPPORTED_DOCUMENT_EXTS, SUPPORTED_IMAGE_EXTS, SUPPORTED_MEDIA_EXTS, SUPPORTED_VIDEO_EXTS


def normalize_path(path: str | Path) -> str:
    return str(Path(path).resolve())


def file_type(path: str | Path) -> str:
    suffix = Path(path).suffix.lower()
    if suffix in SUPPORTED_DOCUMENT_EXTS:
        return "document"
    if suffix in SUPPORTED_IMAGE_EXTS:
        return "image"
    if suffix in SUPPORTED_AUDIO_EXTS:
        return "audio"
    if suffix in SUPPORTED_VIDEO_EXTS:
        return "video"
    return "unknown"


def is_supported_file(path: str | Path) -> bool:
    return Path(path).suffix.lower() in SUPPORTED_MEDIA_EXTS


def iter_files(root: str | Path) -> Iterable[Path]:
    root_path = Path(root)
    for path in sorted(root_path.rglob("*")):
        if path.is_file() and is_supported_file(path):
            yield path


def sha1_file(path: str | Path) -> str:
    h = hashlib.sha1()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


def file_size(path: str | Path) -> int:
    return Path(path).stat().st_size


def file_mtime(path: str | Path) -> float:
    return Path(path).stat().st_mtime


def normalize_text(text: str) -> str:
    text = text.replace("\r", "\n")
    text = re.sub(r"\s+", " ", text).strip()
    return text


def romanize_text(text: str) -> str:
    return unidecode(text).strip()


def best_language(text: str) -> str:
    try:
        return detect_language(text)
    except Exception:
        return "unknown"


def chunk_text(text: str, chunk_size: int = 500, overlap: int = 80) -> List[str]:
    clean = normalize_text(text)
    if not clean:
        return []
    chunks: List[str] = []
    start = 0
    while start < len(clean):
        end = min(len(clean), start + chunk_size)
        chunks.append(clean[start:end])
        start = end - overlap if end - overlap > start else end
    return [chunk for chunk in chunks if chunk.strip()]


def extract_pdf_text(path: str | Path) -> List[Tuple[int, str]]:
    pages: List[Tuple[int, str]] = []
    reader = PdfReader(str(path))
    for idx, page in enumerate(reader.pages, start=1):
        page_text = page.extract_text() or ""
        if page_text.strip():
            pages.append((idx, page_text))
    return pages


def extract_docx_text(path: str | Path) -> str:
    document = DocxDocument(str(path))
    return "\n".join(par.text for par in document.paragraphs if par.text.strip())


def extract_html_text(path: str | Path) -> str:
    soup = BeautifulSoup(Path(path).read_text(encoding="utf-8", errors="ignore"), "html.parser")
    for tag in soup(["script", "style"]):
        tag.decompose()
    return soup.get_text("\n", strip=True)


def extract_csv_text(path: str | Path) -> str:
    rows = []
    with open(path, newline="", encoding="utf-8", errors="ignore") as handle:
        for row in csv.reader(handle):
            rows.append(" | ".join(row))
    return "\n".join(rows)


def extract_json_text(path: str | Path) -> str:
    with open(path, encoding="utf-8", errors="ignore") as handle:
        data = json.load(handle)
    return json.dumps(data, ensure_ascii=False)


def extract_text_from_path(path: str | Path) -> Tuple[str, List[Tuple[int, str]], Optional[str]]:
    file_path = Path(path)
    suffix = file_path.suffix.lower()

    if suffix in {".txt", ".md"}:
        content = file_path.read_text(encoding="utf-8", errors="ignore")
        return content, [(-1, content)], None
    if suffix == ".pdf":
        pages = extract_pdf_text(file_path)
        return "\n".join(page_text for _, page_text in pages), pages, "pdf"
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
    return "", [(-1, "")], None


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    denom = (np.linalg.norm(a) * np.linalg.norm(b))
    if denom == 0:
        return 0.0
    return float(np.dot(a, b) / denom)


def hash_vector(text: str, dim: int = 128) -> np.ndarray:
    vector = np.zeros(dim, dtype=float)
    tokens = re.findall(r"[\w]+", text.lower())
    if not tokens:
        return vector
    for token in tokens:
        idx = int(hashlib.md5(token.encode()).hexdigest(), 16) % dim
        vector[idx] += 1.0
    norm = np.linalg.norm(vector)
    if norm:
        vector = vector / norm
    return vector


def run_command(command: List[str], cwd: Optional[Path] = None) -> Tuple[bool, str]:
    try:
        result = subprocess.run(command, cwd=str(cwd) if cwd else None, capture_output=True, text=True, timeout=120)
        return result.returncode == 0, result.stdout + result.stderr
    except FileNotFoundError as exc:
        return False, str(exc)
    except subprocess.TimeoutExpired as exc:
        return False, str(exc)


def pretty_time(seconds: Optional[float]) -> str:
    if seconds is None:
        return ""
    try:
        total = int(seconds)
        hours = total // 3600
        minutes = (total % 3600) // 60
        secs = total % 60
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
    except Exception:
        return ""


def simple_json_dump(data: Any) -> str:
    return json.dumps(data, indent=2, ensure_ascii=False)


def flatten_text(value: Any) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, (list, tuple)):
        return " ".join(flatten_text(v) for v in value)
    if isinstance(value, dict):
        return " ".join(flatten_text(v) for v in value.values())
    return str(value)
