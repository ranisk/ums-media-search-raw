# Local Setup and Troubleshooting

## Prerequisites

- Windows 10/11, 64-bit Python 3.10–3.12
- FFmpeg on `PATH`: `ffmpeg -version`
- Tesseract OCR on `PATH`: `tesseract --version`
- Local model files for Whisper, multilingual embeddings, NLLB translation, and optional InsightFace/OpenCLIP

## Install

```powershell
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Project-local OCR packs

The app normally reads packs from Tesseract's installed directory. The project
copy in `data\models\tessdata` is a backup/reference. Verify the installed packs:

```powershell
tesseract --list-langs
```

Set `$env:TESSDATA_DIR = "$PWD\data\models\tessdata"` only when you want UMS to use the project copy.

Expected packs: `eng`, `hin`, `tel`, `tam`, `kan`, `mal`, `guj`, and `script/Devanagari`.

## Local model configuration

```powershell
$env:TEXT_MODEL = "$PWD\data\models\multilingual-e5-base"
$env:WHISPER_MODEL = "$PWD\data\models\whisper-base"
$env:OFFLINE_TRANSLATION_MODEL = "$PWD\data\models\nllb-200-distilled-600M"
$env:OFFLINE_CLIP_WEIGHTS = "$PWD\data\models\open_clip_vit_b_32.bin"
$env:INSIGHTFACE_MODEL_ROOT = "$PWD\data\models\insightface"
$env:OCR_LANGUAGES = "eng+hin+tel+tam+kan+mal+guj+script/Devanagari"
```

All runtime model loads are local-only. Missing models disable only their corresponding feature; indexing continues.

## Common errors

| Symptom | Resolution |
| --- | --- |
| `Failed to build dlib` | Ensure `face-recognition` is not in requirements; this project uses InsightFace + ONNX Runtime. |
| `ffmpeg is required` | Install FFmpeg, add its `bin` directory to `PATH`, then reopen PowerShell. |
| OCR returns no text | Verify Tesseract and project-local packs with the command above. |
| No audio transcript | Verify `WHISPER_MODEL` points to a local faster-whisper CTranslate2 model directory. |
| No translation | Verify the local NLLB directory; translation remains empty if absent. |
| No faces | Verify `data\models\insightface\models\buffalo_l\det_10g.onnx` and `w600k_r50.onnx`. |
| Same file reprocesses | Content-identical same-path files should skip; use `--force` only to deliberately rebuild. |
| No search results | Reindex with `--force`, then verify the absolute indexed path using `python ums.py status`. |

## First run

```powershell
python ums.py index C:\media\sample --force
python ums.py search "payment" --explain
```
# Optional extended offline models

The extended models add sound similarity, open-vocabulary logo/region search,
layout-aware tables, and AI form extraction. Download them once while online:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\download_offline_models.ps1 -IncludeExtended
```

```bash
INCLUDE_EXTENDED=1 ./scripts/download_offline_models.sh
```

Normal indexing and search load only project-local model folders and do not use
the internet. Re-running the downloader skips models that already contain both
configuration and weight files. Progress is printed by the script; when run in
the background, redirect it to `extended-model-download.log`.

The optional pyannote diarization model is gated. It requires accepting its
Hugging Face terms and setting `HF_TOKEN` before using `-IncludeGatedSpeech` or
`INCLUDE_GATED_SPEECH=1`. UMS also includes a lightweight MFCC-based `diarize`
command that works without pyannote or any additional gated download.
