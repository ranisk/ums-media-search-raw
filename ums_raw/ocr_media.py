from __future__ import annotations

from pathlib import Path
from typing import Optional

from ums_raw.utils import normalize_text


def ocr_image_file(image_path: str | Path) -> str:
    image_path = Path(image_path)
    if not image_path.exists():
        return ""
    try:
        import pytesseract
        from PIL import Image

        image = Image.open(image_path)
        text = pytesseract.image_to_string(image, lang="eng")
        return normalize_text(text)
    except Exception:
        return ""
