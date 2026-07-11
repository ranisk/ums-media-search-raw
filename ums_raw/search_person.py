from __future__ import annotations

from typing import Any, Dict, List

from ums_raw.database import connect_db
from ums_raw.image_embeddings import create_image_embedding
from ums_raw.utils import cosine_similarity


def search_person_query(reference_image: str) -> List[Dict[str, Any]]:
    conn = connect_db()
    query_vec = create_image_embedding(reference_image)
    rows = conn.execute("SELECT id, file_path, person_id, embedding, timestamp, frame_path FROM face_embeddings ORDER BY id").fetchall()
    results: List[Dict[str, Any]] = []
    for row in rows:
        if not row["embedding"]:
            continue
        vec = __import__("numpy").frombuffer(row["embedding"], dtype=float)
        score = cosine_similarity(query_vec, vec)
        if score <= 0:
            continue
        results.append({
            "file": row["file_path"],
            "score": round(float(score), 4),
            "person_id": row["person_id"],
            "timestamp": row["timestamp"],
            "frame_path": row["frame_path"],
        })
    conn.close()
    return sorted(results, key=lambda item: item["score"], reverse=True)
