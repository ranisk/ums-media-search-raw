from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
DB_PATH = DATA_DIR / "ums.sqlite"
CACHE_DIR = DATA_DIR / "cache"
FRAME_DIR = DATA_DIR / "frames"
EMBEDDING_DIR = DATA_DIR / "embeddings"

DATA_DIR.mkdir(exist_ok=True)
CACHE_DIR.mkdir(exist_ok=True)
FRAME_DIR.mkdir(exist_ok=True)
EMBEDDING_DIR.mkdir(exist_ok=True)

FRAME_INTERVAL = 5
SCENE_WINDOW = 30
TIMELINE_GAP = 5
TOP_K = 5
KW_WEIGHT = 0.4
VEC_WEIGHT = 0.6
TEXT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
IMAGE_MODEL = "open_clip"
WHISPER_MODEL = "base"
OCR_LANGUAGES = "eng"
FACE_SIM_THRESHOLD = 0.5
OBJECT_THRESHOLD = 0.25
LOCAL_LLM_URL = ""
LOCAL_LLM_MODEL = ""

SUPPORTED_DOCUMENT_EXTS = {".txt", ".md", ".pdf", ".docx", ".html", ".csv", ".json"}
SUPPORTED_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tiff", ".tif"}
SUPPORTED_AUDIO_EXTS = {".wav", ".mp3", ".m4a", ".flac", ".aac", ".ogg"}
SUPPORTED_VIDEO_EXTS = {".mp4", ".mkv", ".mov", ".avi", ".webm", ".m4v"}
SUPPORTED_MEDIA_EXTS = SUPPORTED_DOCUMENT_EXTS | SUPPORTED_IMAGE_EXTS | SUPPORTED_AUDIO_EXTS | SUPPORTED_VIDEO_EXTS

MEDIA_TYPE_DOC = "document"
MEDIA_TYPE_IMAGE = "image"
MEDIA_TYPE_AUDIO = "audio"
MEDIA_TYPE_VIDEO = "video"

DEFAULT_JSON = False
