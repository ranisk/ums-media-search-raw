from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from PIL import Image

from ums_raw.utils import normalize_text


def image_to_vector(path: str | Path, dim: int = 128) -> np.ndarray:
    data = Path(path).read_bytes()
    vector = np.zeros(dim, dtype=float)
    for idx in range(dim):
        token = hashlib.md5(f"{idx}:{data[idx % len(data)]:02x}".encode("utf-8")).hexdigest()
        vector[idx] = int(token[:8], 16) / 0xFFFFFFFF
    norm = float(np.linalg.norm(vector))
    if norm > 0:
        vector = vector / norm
    return vector


def create_image_embedding(file_path: str | Path) -> np.ndarray:
    try:
        from open_clip import get_tokenizer, CLIPModel

        model, _, preprocess = open_clip.create_model_and_transforms('ViT-B-32', pretrained='openai')
        image = Image.open(file_path)
        image = preprocess(image).unsqueeze(0)
        with torch.no_grad():
            embed = model.encode_image(image)
        return np.asarray(embed[0], dtype=float)
    except Exception:
        return image_to_vector(file_path)
