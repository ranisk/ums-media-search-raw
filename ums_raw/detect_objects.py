from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

from ums_raw.config import OBJECT_THRESHOLD
from ums_raw.utils import file_type


def detect_objects_for_file(file_path: str | Path) -> List[Dict[str, Any]]:
    file_path = Path(file_path)
    if not file_path.exists():
        return []
    try:
        from ultralytics import YOLO

        model = YOLO("yolov8n.pt")
        results = model(str(file_path), conf=OBJECT_THRESHOLD, verbose=False)
        detections: List[Dict[str, Any]] = []
        for result in results:
            for box in result.boxes:
                if hasattr(box, "cls"):
                    label = result.names[int(box.cls[0])]
                    conf = float(box.conf[0])
                    bbox = [float(v) for v in box.xyxy[0].tolist()]
                    detections.append({
                        "file_path": str(file_path),
                        "media_type": file_type(file_path),
                        "label": label,
                        "confidence": conf,
                        "bbox": bbox,
                        "timestamp": None,
                        "source_file": str(file_path),
                        "metadata_json": {"source": str(file_path)},
                    })
        return detections
    except Exception:
        return []
