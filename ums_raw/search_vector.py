from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np

from ums_raw.database import connect_db, fetch_all_text_embeddings
from ums_raw.text_embeddings import create_text_embedding, load_embedding_blob
from ums_raw.utils import cosine_similarity


def vector_search(query: str, media_type: Optional[str] = None, min_score: float = 0.0) -> List[Dict[str, Any]]:
    conn = connect_db()
    query_vec = create_text_embedding(query)
    rows = fetch_all_text_embeddings(conn)
    results: List[Dict[str, Any]] = []
    for row in rows:
        if media_type and row["media_type"] != media_type:
            continue
        vec = load_embedding_blob(row["vector_blob"])
        score = cosine_similarity(query_vec, vec)
        if score < min_score:
            continue
        results.append({
            "file": row["file_path"],
            "media_type": row["media_type"],
            "source_type": row["source_type"],
            "score": round(float(score), 4),
            "text": row["text"],
        })
    conn.close()
    return sorted(results, key=lambda item: item["score"], reverse=True)
