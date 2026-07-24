"""Download and validate the project's Tesseract language-pack backup."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from urllib.request import urlopen


parser = argparse.ArgumentParser()
parser.add_argument("destination", type=Path)
parser.add_argument("--languages-file", type=Path, required=True)
args = parser.parse_args()

# The fast packs are compact and suitable for local video/image OCR.
BASE_URL = "https://raw.githubusercontent.com/tesseract-ocr/tessdata_fast/main"
LANGUAGE_PACKS = {
    "en": ("eng",), "hi": ("hin",), "te": ("tel",), "ta": ("tam",),
    "kn": ("kan",), "ml": ("mal",), "gu": ("guj",),
    "gom": ("script/Devanagari",), "kok": ("script/Devanagari",),
    "raj": ("script/Devanagari",),
}
config = json.loads(args.languages_file.read_text(encoding="utf-8"))
languages = [str(value).lower() for value in config.get("languages", [])]
PACKS = tuple(dict.fromkeys(pack for language in languages for pack in LANGUAGE_PACKS.get(language, ())))


def is_valid(path: Path) -> bool:
    if not path.is_file() or path.stat().st_size < 1024:
        return False
    with path.open("rb") as handle:
        prefix = handle.read(64).lstrip().lower()
    return not prefix.startswith(b"<!doctype html") and not prefix.startswith(b"<html")


for pack in PACKS:
    destination = args.destination / f"{pack}.traineddata"
    if is_valid(destination):
        print(f"Tesseract pack already available; skipping {pack}")
        continue
    destination.parent.mkdir(parents=True, exist_ok=True)
    url = f"{BASE_URL}/{pack}.traineddata"
    temporary = destination.with_suffix(destination.suffix + ".part")
    print(f"Downloading Tesseract pack {pack}")
    with urlopen(url) as response, temporary.open("wb") as output:
        while block := response.read(1024 * 1024):
            output.write(block)
    if not is_valid(temporary):
        temporary.unlink(missing_ok=True)
        raise RuntimeError(f"Downloaded an invalid Tesseract pack: {pack}")
    os.replace(temporary, destination)
