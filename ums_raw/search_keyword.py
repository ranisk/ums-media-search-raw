from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

from ums_raw.database import connect_db, fetch_keyword_rows
from ums_raw.utils import normalize_text


def keyword_search(query: str, media_type: Optional[str] = None, extension: Optional[str] = None, directory: Optional[str] = None, source_type: Optional[str] = None, min_score: float = 0.0, object_label: Optional[str] = None, transcript_only: bool = False, ocr_only: bool = False, document_only: bool = False, video_only: bool = False, audio_only: bool = False, image_only: bool = False) -> List[Dict[str, Any]]:
    conn = connect_db()
    rows = fetch_keyword_rows(conn, query)
    results: List[Dict[str, Any]] = []
    for row in rows:
        if media_type and row["media_type"] != media_type:
            continue
        if extension and not row["file_path"].endswith(extension):
            continue
        if directory and directory not in row["file_path"]:
            continue
        if source_type and row["source_type"] != source_type:
            continue
        if object_label and object_label.lower() not in (row.get("object_labels") or "").lower():
            continue
        if transcript_only and row["source_type"] != "transcript":
            continue
        if ocr_only and row["source_type"] != "ocr":
            continue
        if document_only and row["media_type"] != "document":
            continue
        if video_only and row["media_type"] != "video":
            continue
        if audio_only and row["media_type"] != "audio":
            continue
        if image_only and row["media_type"] != "image":
            continue
        score = 1.0
        if row["text"]:
            score = max(score, min(1.0, len(query.split()) / max(1, len(row["text"].split()))))
        results.append({
            "file": row["file_path"],
            "media_type": row["media_type"],
            "source_type": row["source_type"],
            "score": round(score, 4),
            "text": row["text"],
            "page": row.get("page_number"),
            "start_time": row.get("start_time"),
            "end_time": row.get("end_time"),
            "frame_timestamp": row.get("frame_timestamp"),
        })
    conn.close()
    return sorted(results, key=lambda item: item["score"], reverse=True)
