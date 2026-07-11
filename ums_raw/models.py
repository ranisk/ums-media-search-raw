from __future__ import annotations

from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional


@dataclass
class ChunkRecord:
    file_path: str
    media_type: str
    source_type: str
    page_number: Optional[int] = None
    chunk_number: int = 0
    text: str = ""
    start_time: Optional[float] = None
    end_time: Optional[float] = None
    frame_timestamp: Optional[float] = None
    object_labels: str = ""
    ocr_language: Optional[str] = None
    transcript_language: Optional[str] = None
    normalized_text: Optional[str] = None
    translated_text: Optional[str] = None
    romanized_text: Optional[str] = None

    def as_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class SearchResult:
    file: str
    media_type: str
    source_type: str
    score: float
    text: str
    page: Optional[int] = None
    start_time: Optional[float] = None
    end_time: Optional[float] = None
    frame_timestamp: Optional[float] = None
    frame_path: Optional[str] = None
    object_labels: Optional[str] = None
    person_id: Optional[str] = None

    def as_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class Evidence:
    file: str
    source_type: str
    page_number: Optional[int]
    start_time: Optional[float]
    end_time: Optional[float]
    matched_text: str
    score: float

    def as_dict(self) -> Dict[str, Any]:
        return asdict(self)


def as_line(record: Dict[str, Any]) -> str:
    return "\t".join(str(record.get(key, "")) for key in ["file", "media_type", "source_type", "score", "text"])
