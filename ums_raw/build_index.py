from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Dict, List, Optional

from ums_raw.config import FRAME_INTERVAL, SCENE_WINDOW, DATA_DIR, DB_PATH, EMBEDDING_DIR, FRAME_DIR
from ums_raw.database import add_text_chunk, add_transcript_segment, add_video_frame, add_ocr_result, add_object_detection, init_db, mark_file_error, set_index_status, upsert_media_file, save_text_embedding, save_image_embedding, save_face_embedding
from ums_raw.extract_documents import chunk_document_text, extract_document_text
from ums_raw.extract_audio import extract_audio_to_wav
from ums_raw.transcribe_audio import transcribe_audio_file
from ums_raw.extract_video_frames import extract_video_frames
from ums_raw.ocr_media import ocr_image_file
from ums_raw.detect_faces import detect_faces_for_file
from ums_raw.detect_objects import detect_objects_for_file
from ums_raw.image_embeddings import create_image_embedding
from ums_raw.text_embeddings import create_text_embedding
from ums_raw.utils import file_mtime, file_size, normalize_path, sha1_file, file_type, is_supported_file, best_language, normalize_text, romanize_text


def index_path(path: str | Path, force: bool = False) -> Dict[str, object]:
    conn = init_db()
    root_path = Path(path)
    results = {"indexed": 0, "skipped": 0, "errors": 0}
    for file_path in sorted(root_path.rglob("*")):
        if not file_path.is_file() or not is_supported_file(file_path):
            continue
        normalized = normalize_path(file_path)
        media_type = file_type(normalized)
        if media_type == "unknown":
            continue
        size = file_size(normalized)
        mtime = file_mtime(normalized)
        checksum = sha1_file(normalized)
        record = conn.execute("SELECT * FROM media_files WHERE file_path = ?", (normalized,)).fetchone()
        if record and not force and record["checksum"] == checksum and record["modified_time"] == mtime:
            results["skipped"] += 1
            continue
        try:
            set_index_status(conn, normalized, "indexing", "processing")
            upsert_media_file(conn, normalized, media_type, file_path.suffix.lower(), size, mtime, checksum)
            if media_type == "document":
                content, pages, _ = extract_document_text(normalized)
                chunks = chunk_document_text(normalized, media_type, "document", pages)
                for chunk in chunks:
                    chunk_id = add_text_chunk(conn, chunk)
                    vector = create_text_embedding(chunk["text"])
                    save_text_embedding(conn, chunk_id, normalized, media_type, "document", vector, chunk["text"])
            elif media_type == "audio":
                transcript = transcribe_audio_file(normalized)
                if transcript:
                    for segment in transcript:
                        add_transcript_segment(conn, segment)
                        chunk_id = add_text_chunk(conn, {**segment, "file_path": normalized, "media_type": media_type, "source_type": "transcript", "page_number": None, "chunk_number": 1, "text": segment["transcript"], "normalized_text": normalize_text(segment["transcript"]), "translated_text": segment.get("translated_text") or "", "romanized_text": romanize_text(segment["transcript"]), "object_labels": "", "ocr_language": None, "transcript_language": segment.get("detected_language") or best_language(segment["transcript"]),})
                        vector = create_text_embedding(segment["transcript"])
                        save_text_embedding(conn, chunk_id, normalized, media_type, "transcript", vector, segment["transcript"])
            elif media_type == "video":
                frames = extract_video_frames(normalized, interval=FRAME_INTERVAL)
                for frame in frames:
                    add_video_frame(conn, frame)
                    save_image_embedding(conn, frame["frame_path"], "image", create_image_embedding(frame["frame_path"]), source_type="frame", metadata={"video_path": normalized, "timestamp": frame["timestamp"]})
                    ocr_text = ocr_image_file(frame["frame_path"])
                    if ocr_text:
                        add_ocr_result(conn, {"file_path": normalized, "media_type": media_type, "source_path": normalized, "text": ocr_text, "language": "eng", "confidence": 0.0, "timestamp": frame["timestamp"], "frame_path": frame["frame_path"]})
                    faces = detect_faces_for_file(frame["frame_path"])
                    for face in faces:
                        save_face_embedding(conn, normalized, frame["frame_path"], face["person_id"], face["embedding"], timestamp=frame["timestamp"], frame_path=frame["frame_path"])
                objects = detect_objects_for_file(normalized)
                for obj in objects:
                    add_object_detection(conn, obj)
                transcript = transcribe_audio_file(normalized)
                if transcript:
                    for segment in transcript:
                        add_transcript_segment(conn, segment)
                        chunk_id = add_text_chunk(conn, {**segment, "file_path": normalized, "media_type": media_type, "source_type": "transcript", "page_number": None, "chunk_number": 1, "text": segment["transcript"], "normalized_text": normalize_text(segment["transcript"]), "translated_text": segment.get("translated_text") or "", "romanized_text": romanize_text(segment["transcript"]), "object_labels": "", "ocr_language": None, "transcript_language": segment.get("detected_language") or best_language(segment["transcript"]),})
                        vector = create_text_embedding(segment["transcript"])
                        save_text_embedding(conn, chunk_id, normalized, media_type, "transcript", vector, segment["transcript"])
            elif media_type == "image":
                save_image_embedding(conn, normalized, media_type, create_image_embedding(normalized), source_type="image")
                ocr_text = ocr_image_file(normalized)
                if ocr_text:
                    add_ocr_result(conn, {"file_path": normalized, "media_type": media_type, "source_path": normalized, "text": ocr_text, "language": "eng", "confidence": 0.0, "timestamp": None, "frame_path": normalized})
                objects = detect_objects_for_file(normalized)
                for obj in objects:
                    add_object_detection(conn, obj)
                faces = detect_faces_for_file(normalized)
                for face in faces:
                    save_face_embedding(conn, normalized, normalized, face["person_id"], face["embedding"], timestamp=None, frame_path=normalized)
                chunk_id = add_text_chunk(conn, {"file_path": normalized, "media_type": media_type, "source_type": "ocr", "page_number": None, "chunk_number": 1, "text": ocr_text or "", "start_time": None, "end_time": None, "frame_timestamp": None, "object_labels": " ".join(obj["label"] for obj in objects), "ocr_language": "eng", "transcript_language": None, "normalized_text": normalize_text(ocr_text or ""), "translated_text": "", "romanized_text": romanize_text(ocr_text or "")})
                if ocr_text:
                    vector = create_text_embedding(ocr_text)
                    save_text_embedding(conn, chunk_id, normalized, media_type, "ocr", vector, ocr_text)
            upsert_media_file(conn, normalized, media_type, file_path.suffix.lower(), size, mtime, checksum)
            set_index_status(conn, normalized, "indexed", "ok")
            results["indexed"] += 1
        except Exception as exc:
            mark_file_error(conn, normalized, str(exc))
            results["errors"] += 1
    conn.close()
    return results
