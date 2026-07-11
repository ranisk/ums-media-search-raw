from __future__ import annotations

from typing import Any, Dict, List, Optional

from ums_raw.config import KW_WEIGHT, VEC_WEIGHT
from ums_raw.search_keyword import keyword_search
from ums_raw.search_vector import vector_search


def hybrid_search(query: str, media_type: Optional[str] = None, min_score: float = 0.0) -> List[Dict[str, Any]]:
    keyword_hits = keyword_search(query, media_type=media_type, min_score=min_score)
    vector_hits = vector_search(query, media_type=media_type, min_score=min_score)
    merged: Dict[str, Dict[str, Any]] = {}
    for item in keyword_hits:
        key = (item["file"], item["source_type"], item.get("page"), item.get("start_time"), item.get("end_time"))
        merged[key] = {
            **item,
            "keyword_score": item["score"],
            "vector_score": 0.0,
        }
    for item in vector_hits:
        key = (item["file"], item["source_type"], item.get("page"), item.get("start_time"), item.get("end_time"))
        if key not in merged:
            merged[key] = {
                "file": item["file"],
                "media_type": item["media_type"],
                "source_type": item["source_type"],
                "score": 0.0,
                "text": item["text"],
                "page": None,
                "start_time": None,
                "end_time": None,
                "keyword_score": 0.0,
                "vector_score": 0.0,
            }
        merged[key]["vector_score"] = item["score"]
    results = []
    for item in merged.values():
        keyword_score = item["keyword_score"]
        vector_score = item["vector_score"]
        combined = (KW_WEIGHT * keyword_score) + (VEC_WEIGHT * vector_score)
        if combined < min_score:
            continue
        item["score"] = round(combined, 4)
        results.append(item)
    return sorted(results, key=lambda entry: entry["score"], reverse=True)
