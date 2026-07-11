from __future__ import annotations

from typing import Any, Dict, List, Optional

from ums_raw.database import connect_db, fetch_all_image_embeddings
from ums_raw.image_embeddings import create_image_embedding
from ums_raw.utils import cosine_similarity


def search_image_query(query_image: str) -> List[Dict[str, Any]]:
    conn = connect_db()
    query_vec = create_image_embedding(query_image)
    rows = fetch_all_image_embeddings(conn)
    results: List[Dict[str, Any]] = []
    for row in rows:
        if not row["vector_blob"]:
            continue
        vec = __import__("numpy").frombuffer(row["vector_blob"], dtype=float)
        score = cosine_similarity(query_vec, vec)
        if score <= 0:
            continue
        results.append({
            "file": row["file_path"],
            "media_type": row["media_type"],
            "source_type": row["source_type"],
            "score": round(float(score), 4),
            "text": row["file_path"],
            "frame_path": row["file_path"],
        })
    conn.close()
    return sorted(results, key=lambda item: item["score"], reverse=True)
