from __future__ import annotations

from typing import Any, Dict, List

from ums_raw.database import connect_db
from ums_raw.utils import cosine_similarity
from ums_raw.image_embeddings import create_image_embedding
from ums_raw.text_embeddings import create_text_embedding


def similar_file(file_path: str) -> List[Dict[str, Any]]:
    conn = connect_db()
    query_vec = None
    suffix = file_path.lower().rsplit('.', 1)[-1]
    if suffix in {"jpg", "jpeg", "png", "bmp", "webp", "tiff", "tif"}:
        query_vec = create_image_embedding(file_path)
    else:
        query_vec = create_text_embedding(file_path)

    rows = conn.execute("SELECT chunk_id, file_path, media_type, source_type, vector_blob, text FROM text_embeddings ORDER BY id").fetchall()
    results: List[Dict[str, Any]] = []
    for row in rows:
        vec = __import__("numpy").frombuffer(row["vector_blob"], dtype=float)
        score = cosine_similarity(query_vec, vec)
        results.append({
            "file": row["file_path"],
            "media_type": row["media_type"],
            "source_type": row["source_type"],
            "score": round(float(score), 4),
            "text": row["text"],
        })
    conn.close()
    return sorted(results, key=lambda item: item["score"], reverse=True)
