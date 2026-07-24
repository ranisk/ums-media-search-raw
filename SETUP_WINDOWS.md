# Windows setup and offline model provisioning

This project can run without internet **after** Python packages, system tools,
and model files have been installed/copied locally. The application is written
to avoid downloading model files while indexing or searching.

## Romanized Indian-language search

Romanized spellings are handled offline through `data/romanized_glossary.json`. It includes `swagatham` / `స్వాగతం` -> `welcome` and variants for Telugu, Tamil, Kannada, Malayalam, Gujarati, Hindi/Konkani/Rajasthani. Add frequent words, names, or domain terms using the same `romanized`, `native`, and `english` arrays.

After changing the glossary, re-index source folders containing Romanized OCR, transcript, or document text:

```powershell
python ums.py index C:\media\test-set --force
```

Already indexed English/native evidence is searchable immediately because query expansion runs before search. The local NLLB model remains the general translator for native-script sentences; the glossary supplies reliable human-Romanized spellings without internet access.

For general Romanized words, `aksharamukha` is included in `requirements.txt`. It runs locally and generates Telugu, Tamil, Kannada, Malayalam, Gujarati, and Devanagari script candidates automatically; those candidates are then searched and, when the local NLLB folder is provisioned, translated to English. Re-index Romanized documents/OCR/transcripts with `--force` after installing it.

## 1. Python environment

Install 64-bit Python 3.10–3.12, open PowerShell in this folder, then run:

```powershell
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## 2. One-time offline model download

The repository currently contains only the InsightFace files. Download the text semantic-search and translation models once while online:

```powershell
.\.venv\Scripts\Activate.ps1
.\scripts\download_offline_models.ps1
```

If PowerShell reports that script execution is disabled, use a one-process bypass (no administrator access and no permanent policy change):

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\scripts\download_offline_models.ps1
```

Or execute it directly with the same temporary bypass:

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\download_offline_models.ps1
```

The provisioning script uses the active Python environment directly; it does not require a `huggingface-cli` command on `PATH`.

Add local audio transcription weights if required:

```powershell
.\scripts\download_offline_models.ps1 -IncludeWhisper
```

This creates local semantic-search, translation, object-detection, face-recognition, and image-similarity model files under `data\models`. Afterwards UMS loads only these local folders and does not download models while indexing or searching.

It also downloads verified copies of the configured Tesseract `eng`, `hin`, `tel`, `tam`, `kan`, `mal`, `guj`, and Devanagari script packs into `data\models\tessdata`, replacing an invalid HTML file if one was copied accidentally.

## Configure supported languages

Edit `data\languages.json` before running the provisioner. For example, to support only English, Telugu, and Tamil:

```json
{"languages": ["en", "te", "ta"]}
```

The configuration controls OCR language packs and Romanized-text native-script candidates. Run the downloader again after changing it; it skips existing packs and downloads only newly selected ones. E5, NLLB, Whisper, YOLO, InsightFace, and OpenCLIP are shared models and are not downloaded per language.

It is safe to run the provisioning script again: completed model folders are detected and skipped. A partially downloaded folder is resumed/downloaded again.

## Linux model provisioning

After installing the Python requirements, run this once while online:

```bash
chmod +x scripts/download_offline_models.sh
./scripts/download_offline_models.sh
```

It downloads the semantic E5, NLLB translation, Faster-Whisper, YOLO object-detection, InsightFace face-recognition, and OpenCLIP image-similarity weights into `data/models`. Re-running it skips complete local models.

If `py` is unavailable, use the full path to your Python executable. Do not
install `face-recognition` or `dlib`; this project uses InsightFace instead.

## 2. System tools

Install these tools and add their executable folders to `PATH`.

| Tool | Used for | Verify |
| --- | --- | --- |
| FFmpeg | video frames and media conversion | `ffmpeg -version` |
| Tesseract OCR | image/video-frame OCR | `tesseract --version` |

Install the Tesseract language packs required for your media: `eng`, `hin`,
`tel`, `tam`, `kan`, `mal`, `guj`, and `script/Devanagari`. Copy these into
Tesseract normally uses its installed `tessdata` directory. The project-local
`data\models\tessdata` folder is a backup/reference copy. Verify the installed
packs with:

```powershell
tesseract --list-langs
```

To force UMS to use the project copy—for example on another offline machine—set:

```powershell
$env:TESSDATA_DIR = "$PWD\data\models\tessdata"
```

If Tesseract is not on `PATH`, set its install directory before running Python:

```powershell
$env:PATH = "C:\Program Files\Tesseract-OCR;$env:PATH"
```

## 3. Local model folders

Create the project-local model root:

```powershell
New-Item -ItemType Directory -Force data\models | Out-Null
```

Obtain models on a connected machine, copy them to the offline machine, and
extract them into these paths:

```text
data/models/
  nllb-200-distilled-600M/              # NLLB translation model files
  multilingual-e5-base/                 # SentenceTransformer embedding model files
  whisper-base/                          # faster-whisper CTranslate2 model files
  open_clip_vit_b_32.bin                 # optional local OpenCLIP weights
  insightface/models/buffalo_l/
    det_10g.onnx
    w600k_r50.onnx
```

The InsightFace `buffalo_l` pack is available from the official
[InsightFace v0.7 release](https://github.com/deepinsight/insightface/releases/tag/v0.7).
Extract `buffalo_l.zip` into `data\models\insightface\models`.

## 4. Point the application at local models

Set these variables in the PowerShell session before indexing. They prevent
the model libraries from needing a model name that might otherwise be fetched.

```powershell
$env:TEXT_MODEL = "$PWD\data\models\multilingual-e5-base"
$env:WHISPER_MODEL = "$PWD\data\models\faster-whisper-base"
$env:OFFLINE_TRANSLATION_MODEL = "$PWD\data\models\nllb-200-distilled-600M"
$env:OFFLINE_CLIP_WEIGHTS = "$PWD\data\models\open_clip_vit_b_32.bin"
$env:INSIGHTFACE_MODEL_ROOT = "$PWD\data\models\insightface"
$env:OCR_LANGUAGES = "eng+hin+tel+tam+kan+mal+guj+script/Devanagari"
```

The translation, visual embedding, and face features safely return no result
when their model files are missing; they never download models at runtime.

## 5. Run

```powershell
python ums.py index C:\media --force
python ums.py search "payment discussion" --explain
python ums.py timeline C:\media\example.mp4 --explain
```

Use `--force` after adding/changing local models so existing files are indexed
with the newly available capabilities.

## Troubleshooting

- `Failed to build dlib`: remove/comment `face-recognition`; it is not needed.
- `ffmpeg is required`: install FFmpeg and reopen PowerShell after updating
  `PATH`.
- No OCR results: verify `tesseract --list-langs` contains the requested packs.
- No transcription/translation/faces: verify the corresponding local model
  folder and PowerShell environment variable above.
