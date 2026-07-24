#!/usr/bin/env bash
# One-time model download. Normal UMS indexing/search uses only local files.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODELS="$ROOT/data/models"
PYTHON_BIN="${PYTHON_BIN:-python3}"
mkdir -p "$MODELS"

"$PYTHON_BIN" -m pip install --upgrade huggingface_hub

get_model() {
  local repository="$1" folder="$2"
  local destination="$MODELS/$folder"
  if [[ -f "$destination/config.json" ]] && { [[ -f "$destination/model.safetensors" ]] || [[ -f "$destination/pytorch_model.bin" ]] || [[ -f "$destination/model.bin" ]]; }; then
    echo "Already available locally; skipping $repository"
    return
  fi
  "$PYTHON_BIN" "$ROOT/scripts/download_offline_model.py" "$repository" "$destination"
}

get_model intfloat/multilingual-e5-base multilingual-e5-base
get_model facebook/nllb-200-distilled-600M nllb-200-distilled-600M
get_model Systran/faster-whisper-base faster-whisper-base
"$PYTHON_BIN" "$ROOT/scripts/provision_vision_models.py" "$MODELS"
"$PYTHON_BIN" "$ROOT/scripts/provision_tessdata.py" "$MODELS/tessdata" --languages-file "$ROOT/data/languages.json"

if [[ "${INCLUDE_ADVANCED:-0}" == "1" ]]; then
  "$PYTHON_BIN" -m pip install librosa soundfile
  get_model Salesforce/blip-image-captioning-base blip-image-captioning-base
  get_model Salesforce/blip-vqa-base blip-vqa-base
  get_model MIT/ast-finetuned-audioset-10-10-0.4593 ast-audioset
  get_model microsoft/trocr-base-handwritten trocr-base-handwritten
  get_model MoritzLaurer/mDeBERTa-v3-base-mnli-xnli mdeberta-v3-base-mnli-xnli
fi

if [[ "${INCLUDE_EXTENDED:-0}" == "1" ]]; then
  "$PYTHON_BIN" -m pip install librosa soundfile timm sentencepiece
  get_model laion/clap-htsat-unfused clap-htsat-unfused
  get_model google/owlvit-base-patch32 owlvit-base-patch32
  get_model microsoft/table-transformer-detection table-transformer-detection
  get_model microsoft/table-transformer-structure-recognition table-transformer-structure-recognition
  get_model naver-clova-ix/donut-base-finetuned-cord-v2 donut-cord-v2
fi

if [[ "${INCLUDE_GATED_SPEECH:-0}" == "1" ]]; then
  if [[ -z "${HF_TOKEN:-}" ]]; then
    echo "HF_TOKEN is required and pyannote model terms must be accepted." >&2
  else
    get_model pyannote/speaker-diarization-3.1 speaker-diarization-3.1 || true
  fi
fi

echo "Done. All UMS model files are local under $MODELS."
