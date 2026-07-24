<#
One-time model provisioning. Run while connected to the internet; all normal
index/search runtime calls stay offline because the application uses only the
directories created here.
#>
param(
    [switch]$IncludeWhisper,
    [switch]$IncludeClip,
    [switch]$IncludeAdvanced,
    [switch]$IncludeExtended,
    [switch]$IncludeGatedSpeech
)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$models = Join-Path $root 'data\models'
New-Item -ItemType Directory -Force -Path $models | Out-Null
$python = if ($env:PYTHON_BIN) { $env:PYTHON_BIN } elseif (Test-Path (Join-Path $root '.venv\Scripts\python.exe')) { Join-Path $root '.venv\Scripts\python.exe' } else { 'python' }

& $python -m pip install --upgrade huggingface_hub
$downloader = Join-Path $PSScriptRoot 'download_offline_model.py'

function Get-OfflineModel([string]$Repository, [string]$Folder) {
    $destination = Join-Path $models $Folder
    $hasConfig = Test-Path (Join-Path $destination 'config.json')
    $hasWeights = (Test-Path (Join-Path $destination 'model.safetensors')) -or `
                  (Test-Path (Join-Path $destination 'pytorch_model.bin')) -or `
                  (Test-Path (Join-Path $destination 'model.bin'))
    if ($hasConfig -and $hasWeights) {
        Write-Host "Already available locally; skipping $Repository"
        return
    }
    & $python $downloader $Repository $destination
}

Get-OfflineModel intfloat/multilingual-e5-base multilingual-e5-base
Get-OfflineModel facebook/nllb-200-distilled-600M nllb-200-distilled-600M
 $hasYolo = Test-Path (Join-Path $models 'yolov8n.pt')
 $hasInsightFace = (Test-Path (Join-Path $models 'insightface\models\buffalo_l\det_10g.onnx')) -and `
                   (Test-Path (Join-Path $models 'insightface\models\buffalo_l\w600k_r50.onnx'))
 if ($hasYolo -and $hasInsightFace) {
     Write-Host 'YOLO and InsightFace are already available locally; skipping vision provisioning.'
 } else {
     & $python (Join-Path $PSScriptRoot 'provision_vision_models.py') $models
 }
& $python (Join-Path $PSScriptRoot 'provision_tessdata.py') (Join-Path $models 'tessdata') --languages-file (Join-Path $root 'data\languages.json')

if ($IncludeWhisper) {
    Get-OfflineModel Systran/faster-whisper-base faster-whisper-base
}
if ($IncludeClip) {
    Write-Warning 'CLIP needs an OpenCLIP-compatible checkpoint. Provision it separately and set OFFLINE_CLIP_WEIGHTS to that file.'
}
if ($IncludeAdvanced) {
    & $python -m pip install librosa soundfile
    Get-OfflineModel Salesforce/blip-image-captioning-base blip-image-captioning-base
    Get-OfflineModel Salesforce/blip-vqa-base blip-vqa-base
    Get-OfflineModel MIT/ast-finetuned-audioset-10-10-0.4593 ast-audioset
    Get-OfflineModel microsoft/trocr-base-handwritten trocr-base-handwritten
    Get-OfflineModel MoritzLaurer/mDeBERTa-v3-base-mnli-xnli mdeberta-v3-base-mnli-xnli
}
if ($IncludeExtended) {
    & $python -m pip install librosa soundfile timm sentencepiece
    Get-OfflineModel laion/clap-htsat-unfused clap-htsat-unfused
    Get-OfflineModel google/owlvit-base-patch32 owlvit-base-patch32
    Get-OfflineModel microsoft/table-transformer-detection table-transformer-detection
    Get-OfflineModel microsoft/table-transformer-structure-recognition table-transformer-structure-recognition
    Get-OfflineModel naver-clova-ix/donut-base-finetuned-cord-v2 donut-cord-v2
}
if ($IncludeGatedSpeech) {
    if (-not $env:HF_TOKEN) {
        Write-Warning 'HF_TOKEN is required, and pyannote model terms must be accepted on Hugging Face.'
    } else {
        try { Get-OfflineModel pyannote/speaker-diarization-3.1 speaker-diarization-3.1 }
        catch { Write-Warning "Could not download gated pyannote model: $($_.Exception.Message)" }
    }
}

Write-Host 'Done. Models are local under data\models; normal UMS use is offline.'
