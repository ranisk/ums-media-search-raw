from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from ums_raw.config import WHISPER_MODEL
from ums_raw.utils import normalize_text, pretty_time, run_command


def transcribe_audio_file(audio_path: str | Path) -> List[Dict[str, Any]]:
    audio_path = Path(audio_path)
    if not audio_path.exists():
        return []
    try:
        from faster_whisper import WhisperModel

        model = WhisperModel(WHISPER_MODEL, device="cpu", compute_type="int8")
        segments, info = model.transcribe(str(audio_path), beam_size=5)
        results: List[Dict[str, Any]] = []
        for segment in segments:
            results.append({
                "file_path": str(audio_path),
                "media_type": "audio",
                "start_time": float(segment.start),
                "end_time": float(segment.end),
                "transcript": normalize_text(segment.text),
                "translated_text": "",
                "detected_language": getattr(info, "language", "unknown"),
                "metadata_json": {"source": str(audio_path)}
            })
        return results
    except Exception:
        return []
