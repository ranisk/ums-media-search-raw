from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any, Dict, List

from ums_raw.config import CACHE_DIR, FRAME_INTERVAL
from ums_raw.utils import run_command


def extract_video_frames(video_path: str | Path, interval: int = FRAME_INTERVAL) -> List[Dict[str, Any]]:
    video_path = Path(video_path)
    if not video_path.exists():
        raise FileNotFoundError(f"Missing video file: {video_path}")
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise FileNotFoundError("ffmpeg is required for frame extraction")
    frame_dir = CACHE_DIR / "frames" / video_path.stem
    frame_dir.mkdir(parents=True, exist_ok=True)
    output_pattern = frame_dir / "frame_%04d.jpg"
    cmd = [ffmpeg, "-y", "-i", str(video_path), "-vf", f"fps=1/{interval}", str(output_pattern)]
    ok, output = run_command(cmd)
    if not ok:
        raise RuntimeError(output)
    results: List[Dict[str, Any]] = []
    for idx, frame_path in enumerate(sorted(frame_dir.glob("*.jpg")), start=1):
        timestamp = (idx - 1) * interval
        results.append({
            "video_path": str(video_path),
            "frame_path": str(frame_path),
            "timestamp": timestamp,
            "frame_number": idx,
            "metadata_json": {"interval": interval},
        })
    return results
