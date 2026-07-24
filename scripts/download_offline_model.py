"""Download one Hugging Face model into a project-local directory."""

from __future__ import annotations

import argparse
from pathlib import Path

from huggingface_hub import snapshot_download


parser = argparse.ArgumentParser()
parser.add_argument("model")
parser.add_argument("destination", type=Path)
args = parser.parse_args()

args.destination.mkdir(parents=True, exist_ok=True)
snapshot_download(repo_id=args.model, local_dir=str(args.destination))
print(f"Downloaded {args.model} to {args.destination}")
