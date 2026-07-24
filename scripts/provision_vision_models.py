"""One-time online provisioning for local InsightFace, YOLO, and OpenCLIP weights."""

from __future__ import annotations

import argparse
import os
from pathlib import Path


parser = argparse.ArgumentParser()
parser.add_argument("models_dir", type=Path)
args = parser.parse_args()
models_dir = args.models_dir
models_dir.mkdir(parents=True, exist_ok=True)

yolo_path = models_dir / "yolov8n.pt"
if not yolo_path.is_file():
    from ultralytics import YOLO
    previous_cwd = Path.cwd()
    os.chdir(models_dir)
    try:
        YOLO("yolov8n.pt")
    finally:
        os.chdir(previous_cwd)
    print(f"Downloaded {yolo_path.name}")
else:
    print("YOLO already available locally; skipping")

face_root = models_dir / "insightface"
required_faces = (face_root / "models" / "buffalo_l" / "det_10g.onnx", face_root / "models" / "buffalo_l" / "w600k_r50.onnx")
if not all(path.is_file() for path in required_faces):
    from insightface.app import FaceAnalysis
    app = FaceAnalysis(name="buffalo_l", root=str(face_root), providers=["CPUExecutionProvider"])
    app.prepare(ctx_id=-1)
    print("Downloaded InsightFace buffalo_l")
else:
    print("InsightFace buffalo_l already available locally; skipping")

clip_candidates = [
    models_dir / "open_clip_vit_b_32.safetensors",
    models_dir / "open_clip_vit_b_32.bin",
    *list((models_dir / "open_clip_cache").glob("models--*/snapshots/*/open_clip_model.safetensors")),
]
if not any(path.is_file() for path in clip_candidates):
    import open_clip
    open_clip.create_model_and_transforms(
        "ViT-B-32", pretrained="laion2b_s34b_b79k", cache_dir=str(models_dir / "open_clip_cache")
    )
    candidates = list((models_dir / "open_clip_cache").rglob("open_clip_model.safetensors")) + list((models_dir / "open_clip_cache").rglob("*.bin"))
    if not candidates:
        raise RuntimeError("OpenCLIP downloaded no supported checkpoint")
    print(f"Downloaded OpenCLIP ViT-B-32 to {candidates[0]}")
else:
    print("OpenCLIP already available locally; skipping")
