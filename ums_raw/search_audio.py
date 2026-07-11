from __future__ import annotations

from typing import Any, Dict, List

from ums_raw.database import connect_db
from ums_raw.search_vector import vector_search
from ums_raw.text_embeddings import create_text_embedding
from ums_raw.transcribe_audio import transcribe_audio_file
from ums_raw.utils import cosine_similarity, normalize_text


def search_audio_query(audio_path: str) -> List[Dict[str, Any]]:
    transcribed = transcribe_audio_file(audio_path)
    if not transcribed:
        return []
    query_text = " ".join(segment["transcript"] for segment in transcribed if segment.get("transcript"))
    query_vec = create_text_embedding(query_text)
    conn = connect_db()
    results: List[Dict[str, Any]] = []
    for row in conn.execute("SELECT id, file_path, media_type, source_type, text, start_time, end_time FROM text_chunks WHERE media_type IN ('audio', 'video') ORDER BY id").fetchall():
        vec_blob = conn.execute("SELECT vector_blob FROM text_embeddings WHERE chunk_id = ?", (row["id"],)).fetchone()
        if not vec_blob:
            continue
        vec = __import__("numpy").frombuffer(vec_blob[0], dtype=float)
        score = cosine_similarity(query_vec, vec)
        if score <= 0:
            continue
        results.append({
            "file": row["file_path"],
            "media_type": row["media_type"],
            "source_type": row["source_type"],
            "score": round(float(score), 4),
            "text": row["text"],
            "start_time": row["start_time"],
            "end_time": row["end_time"],
        })
    conn.close()
    return sorted(results, key=lambda item: item["score"], reverse=True)
