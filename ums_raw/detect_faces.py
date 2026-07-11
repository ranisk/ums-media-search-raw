from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import numpy as np


def detect_faces_for_file(image_path: str | Path) -> List[Dict[str, Any]]:
    image_path = Path(image_path)
    if not image_path.exists():
        return []
    try:
        import face_recognition
        from PIL import Image

        image = face_recognition.load_image_file(str(image_path))
        encodings = face_recognition.face_encodings(image)
        results: List[Dict[str, Any]] = []
        for idx, encoding in enumerate(encodings, start=1):
            results.append({
                "file_path": str(image_path),
                "person_id": f"person_{idx:03d}",
                "embedding": np.asarray(encoding, dtype=float),
                "source_file": str(image_path),
            })
        return results
    except Exception:
        return []
