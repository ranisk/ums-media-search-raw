from __future__ import annotations

from typing import Any, Dict, List, Optional

from ums_raw.database import connect_db


def search_objects(label: str, file_path: Optional[str] = None) -> List[Dict[str, Any]]:
    conn = connect_db()
    if file_path:
        rows = conn.execute("SELECT * FROM object_detections WHERE label LIKE ? AND file_path = ? ORDER BY confidence DESC", (f"%{label}%", file_path)).fetchall()
    else:
        rows = conn.execute("SELECT * FROM object_detections WHERE label LIKE ? ORDER BY confidence DESC", (f"%{label}%",)).fetchall()
    results = []
    for row in rows:
        results.append({
            "file": row["file_path"],
            "media_type": row["media_type"],
            "score": round(float(row["confidence"] or 0.0), 4),
            "text": row["label"],
            "source_type": "object",
            "timestamp": row["timestamp"],
        })
    conn.close()
    return results
