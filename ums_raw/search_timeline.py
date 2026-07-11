from __future__ import annotations

from typing import Any, Dict, List

from ums_raw.database import connect_db


def timeline_search(video_path: str) -> List[Dict[str, Any]]:
    conn = connect_db()
    rows = conn.execute("SELECT file_path, media_type, source_type, text, start_time, end_time FROM text_chunks WHERE file_path = ? ORDER BY start_time", (video_path,)).fetchall()
    collapsed: List[Dict[str, Any]] = []
    current: Dict[str, Any] = {}
    for row in rows:
        if not current:
            current = {"file": row["file_path"], "media_type": row["media_type"], "source_type": row["source_type"], "text": row["text"], "start_time": row["start_time"], "end_time": row["end_time"]}
            continue
        if row["start_time"] and current.get("start_time") and row["start_time"] - current["end_time"] <= 5:
            current["text"] += " " + row["text"]
            current["end_time"] = row["end_time"]
        else:
            collapsed.append(current)
            current = {"file": row["file_path"], "media_type": row["media_type"], "source_type": row["source_type"], "text": row["text"], "start_time": row["start_time"], "end_time": row["end_time"]}
    if current:
        collapsed.append(current)
    conn.close()
    return collapsed
