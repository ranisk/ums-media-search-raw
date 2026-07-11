from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Iterable, List, Sequence

import numpy as np

from ums_raw.config import TEXT_MODEL


def fallback_text_embedding(text: str, dim: int = 128) -> np.ndarray:
    vector = np.zeros(dim, dtype=float)
    cleaned = text.lower()
    tokens = [part for part in cleaned.replace("\n", " ").split(" ") if part]
    if not tokens:
        return vector
    for token in tokens:
        idx = int(hashlib.md5(token.encode("utf-8")).hexdigest(), 16) % dim
        vector[idx] += 1.0
    norm = float(np.linalg.norm(vector))
    if norm > 0:
        vector = vector / norm
    return vector


def create_text_embedding(text: str, model_name: str | None = None) -> np.ndarray:
    model_name = model_name or TEXT_MODEL
    try:
        if model_name and "sentence-transformers" in model_name:
            from sentence_transformers import SentenceTransformer

            cached = Path(os.environ.get("HF_HOME", "~/.cache/huggingface")) / "sentence-transformers"
            cached.mkdir(parents=True, exist_ok=True)
            model = SentenceTransformer(model_name, cache_folder=str(cached))
            embedding = model.encode([text], show_progress_bar=False)[0]
            return np.asarray(embedding, dtype=float)
    except Exception:
        pass
    return fallback_text_embedding(text)


def embed_texts(texts: Sequence[str], model_name: str | None = None) -> List[np.ndarray]:
    return [create_text_embedding(text, model_name=model_name) for text in texts]


def load_embedding_blob(blob: bytes) -> np.ndarray:
    return np.frombuffer(blob, dtype=float)
