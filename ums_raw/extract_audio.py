from __future__ import annotations

import shutil
from pathlib import Path
from typing import List, Optional

from ums_raw.config import CACHE_DIR
from ums_raw.utils import normalize_path, run_command


def extract_audio_to_wav(media_path: str | Path, output_dir: str | Path | None = None) -> Optional[Path]:
    audio_path = Path(media_path)
    if not audio_path.exists():
        raise FileNotFoundError(f"Missing source file: {audio_path}")
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise FileNotFoundError("ffmpeg is required for audio extraction")
    output_dir = Path(output_dir) if output_dir else CACHE_DIR / "audio"
    output_dir.mkdir(parents=True, exist_ok=True)
    target = output_dir / f"{audio_path.stem}.wav"
    command = [ffmpeg, "-y", "-i", str(audio_path), "-vn", "-acodec", "pcm_s16le", "-ar", "16000", str(target)]
    ok, output = run_command(command)
    if not ok:
        raise RuntimeError(output)
    return target
