from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import numpy as np

from ums_raw.config import DB_PATH, DB_PATH as DB_FILE


def connect_db() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_FILE)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    return conn


def init_db() -> sqlite3.Connection:
    conn = connect_db()
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS media_files (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            file_path TEXT UNIQUE,
            media_type TEXT,
            file_extension TEXT,
            file_size INTEGER,
            modified_time REAL,
            checksum TEXT,
            indexing_status TEXT DEFAULT 'pending',
            indexing_error TEXT,
            indexed_at REAL,
            source_type TEXT DEFAULT 'file',
            metadata_json TEXT
        );

        CREATE TABLE IF NOT EXISTS text_chunks (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            file_path TEXT,
            media_type TEXT,
            source_type TEXT,
            page_number INTEGER,
            chunk_number INTEGER,
            text TEXT,
            start_time REAL,
            end_time REAL,
            frame_timestamp REAL,
            object_labels TEXT,
            ocr_language TEXT,
            transcript_language TEXT,
            normalized_text TEXT,
            translated_text TEXT,
            romanized_text TEXT,
            metadata_json TEXT
        );

        CREATE VIRTUAL TABLE IF NOT EXISTS text_chunks_fts USING fts5(
            file_path,
            media_type,
            source_type,
            text,
            page_number,
            start_time,
            end_time,
            object_labels,
            ocr_language,
            transcript_language,
            tokenize='porter unicode61'
        );

        CREATE TABLE IF NOT EXISTS transcript_segments (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            file_path TEXT,
            media_type TEXT,
            start_time REAL,
            end_time REAL,
            transcript TEXT,
            translated_text TEXT,
            detected_language TEXT,
            metadata_json TEXT
        );

        CREATE TABLE IF NOT EXISTS ocr_results (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            file_path TEXT,
            media_type TEXT,
            source_path TEXT,
            text TEXT,
            language TEXT,
            confidence REAL,
            timestamp REAL,
            frame_path TEXT,
            metadata_json TEXT
        );

        CREATE TABLE IF NOT EXISTS video_frames (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            video_path TEXT,
            frame_path TEXT,
            timestamp REAL,
            frame_number INTEGER,
            metadata_json TEXT
        );

        CREATE TABLE IF NOT EXISTS object_detections (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            file_path TEXT,
            media_type TEXT,
            label TEXT,
            confidence REAL,
            bbox TEXT,
            timestamp REAL,
            source_file TEXT,
            metadata_json TEXT
        );

        CREATE TABLE IF NOT EXISTS face_embeddings (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            file_path TEXT,
            source_file TEXT,
            person_id TEXT,
            embedding BLOB,
            timestamp REAL,
            frame_path TEXT,
            metadata_json TEXT
        );

        CREATE TABLE IF NOT EXISTS person_clusters (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            person_id TEXT,
            file_path TEXT,
            cluster_label TEXT,
            metadata_json TEXT
        );

        CREATE TABLE IF NOT EXISTS text_embeddings (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            chunk_id INTEGER UNIQUE,
            file_path TEXT,
            media_type TEXT,
            source_type TEXT,
            vector_blob BLOB,
            text TEXT
        );

        CREATE TABLE IF NOT EXISTS image_embeddings (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            file_path TEXT,
            media_type TEXT,
            vector_blob BLOB,
            source_type TEXT,
            metadata_json TEXT
        );

        CREATE TABLE IF NOT EXISTS indexing_status (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            file_path TEXT UNIQUE,
            status TEXT,
            message TEXT,
            updated_at REAL
        );

        CREATE INDEX IF NOT EXISTS idx_text_chunks_file ON text_chunks(file_path);
        CREATE INDEX IF NOT EXISTS idx_text_chunks_media ON text_chunks(media_type);
        CREATE INDEX IF NOT EXISTS idx_transcript_segments_file ON transcript_segments(file_path);
        CREATE INDEX IF NOT EXISTS idx_ocr_results_file ON ocr_results(file_path);
        CREATE INDEX IF NOT EXISTS idx_video_frames_video ON video_frames(video_path);
        CREATE INDEX IF NOT EXISTS idx_object_detections_file ON object_detections(file_path);
        CREATE INDEX IF NOT EXISTS idx_face_embeddings_file ON face_embeddings(file_path);
        """
    )
    conn.commit()
    return conn


def upsert_media_file(conn: sqlite3.Connection, file_path: str, media_type: str, file_extension: str, file_size: int, modified_time: float, checksum: str, source_type: str = "file", metadata: Optional[Dict[str, Any]] = None) -> None:
    payload = json.dumps(metadata or {}, ensure_ascii=False)
    conn.execute(
        """
        INSERT INTO media_files(file_path, media_type, file_extension, file_size, modified_time, checksum, indexing_status, indexed_at, source_type, metadata_json)
        VALUES (?, ?, ?, ?, ?, ?, 'indexed', ?, ?, ?)
        ON CONFLICT(file_path)
        DO UPDATE SET
            media_type=excluded.media_type,
            file_extension=excluded.file_extension,
            file_size=excluded.file_size,
            modified_time=excluded.modified_time,
            checksum=excluded.checksum,
            indexing_status='indexed',
            indexed_at=excluded.indexed_at,
            source_type=excluded.source_type,
            metadata_json=excluded.metadata_json
        """,
        (file_path, media_type, file_extension, file_size, modified_time, checksum, __import__("time").time(), source_type, payload),
    )
    conn.commit()


def mark_file_error(conn: sqlite3.Connection, file_path: str, message: str) -> None:
    conn.execute(
        """
        INSERT INTO media_files(file_path, media_type, file_extension, file_size, modified_time, checksum, indexing_status, indexing_error, indexed_at)
        VALUES (?, 'unknown', '', 0, 0, '', 'error', ?, ?)
        ON CONFLICT(file_path)
        DO UPDATE SET indexing_status='error', indexing_error=excluded.indexing_error, indexed_at=excluded.indexed_at
        """,
        (file_path, message, __import__("time").time()),
    )
    conn.execute(
        "INSERT INTO indexing_status(file_path, status, message, updated_at) VALUES (?, 'error', ?, ?) ON CONFLICT(file_path) DO UPDATE SET status='error', message=excluded.message, updated_at=excluded.updated_at",
        (file_path, message, __import__("time").time()),
    )
    conn.commit()


def add_text_chunk(conn: sqlite3.Connection, record: Dict[str, Any]) -> int:
    cur = conn.execute(
        """
        INSERT INTO text_chunks(
            file_path, media_type, source_type, page_number, chunk_number, text,
            start_time, end_time, frame_timestamp, object_labels, ocr_language,
            transcript_language, normalized_text, translated_text, romanized_text, metadata_json
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            record.get("file_path"),
            record.get("media_type"),
            record.get("source_type"),
            record.get("page_number"),
            record.get("chunk_number"),
            record.get("text"),
            record.get("start_time"),
            record.get("end_time"),
            record.get("frame_timestamp"),
            record.get("object_labels"),
            record.get("ocr_language"),
            record.get("transcript_language"),
            record.get("normalized_text"),
            record.get("translated_text"),
            record.get("romanized_text"),
            json.dumps(record.get("metadata_json") or {}, ensure_ascii=False),
        ),
    )
    conn.commit()
    chunk_id = cur.lastrowid
    conn.execute(
        "INSERT INTO text_chunks_fts(file_path, media_type, source_type, text, page_number, start_time, end_time, object_labels, ocr_language, transcript_language) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (
            record.get("file_path"),
            record.get("media_type"),
            record.get("source_type"),
            record.get("text"),
            record.get("page_number"),
            record.get("start_time"),
            record.get("end_time"),
            record.get("object_labels"),
            record.get("ocr_language"),
            record.get("transcript_language"),
        ),
    )
    conn.commit()
    return chunk_id


def add_transcript_segment(conn: sqlite3.Connection, record: Dict[str, Any]) -> None:
    conn.execute(
        """
        INSERT INTO transcript_segments(file_path, media_type, start_time, end_time, transcript, translated_text, detected_language, metadata_json)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            record.get("file_path"),
            record.get("media_type"),
            record.get("start_time"),
            record.get("end_time"),
            record.get("transcript"),
            record.get("translated_text"),
            record.get("detected_language"),
            json.dumps(record.get("metadata_json") or {}, ensure_ascii=False),
        ),
    )
    conn.commit()


def add_ocr_result(conn: sqlite3.Connection, record: Dict[str, Any]) -> None:
    conn.execute(
        """
        INSERT INTO ocr_results(file_path, media_type, source_path, text, language, confidence, timestamp, frame_path, metadata_json)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            record.get("file_path"),
            record.get("media_type"),
            record.get("source_path"),
            record.get("text"),
            record.get("language"),
            record.get("confidence"),
            record.get("timestamp"),
            record.get("frame_path"),
            json.dumps(record.get("metadata_json") or {}, ensure_ascii=False),
        ),
    )
    conn.commit()


def add_video_frame(conn: sqlite3.Connection, record: Dict[str, Any]) -> None:
    conn.execute(
        """
        INSERT INTO video_frames(video_path, frame_path, timestamp, frame_number, metadata_json)
        VALUES (?, ?, ?, ?, ?)
        """,
        (
            record.get("video_path"),
            record.get("frame_path"),
            record.get("timestamp"),
            record.get("frame_number"),
            json.dumps(record.get("metadata_json") or {}, ensure_ascii=False),
        ),
    )
    conn.commit()


def add_object_detection(conn: sqlite3.Connection, record: Dict[str, Any]) -> None:
    conn.execute(
        """
        INSERT INTO object_detections(file_path, media_type, label, confidence, bbox, timestamp, source_file, metadata_json)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            record.get("file_path"),
            record.get("media_type"),
            record.get("label"),
            record.get("confidence"),
            json.dumps(record.get("bbox") or []),
            record.get("timestamp"),
            record.get("source_file"),
            json.dumps(record.get("metadata_json") or {}, ensure_ascii=False),
        ),
    )
    conn.commit()


def save_text_embedding(conn: sqlite3.Connection, chunk_id: int, file_path: str, media_type: str, source_type: str, vector: np.ndarray, text: str) -> None:
    conn.execute(
        "INSERT INTO text_embeddings(chunk_id, file_path, media_type, source_type, vector_blob, text) VALUES (?, ?, ?, ?, ?, ?) ON CONFLICT(chunk_id) DO UPDATE SET file_path=excluded.file_path, media_type=excluded.media_type, source_type=excluded.source_type, vector_blob=excluded.vector_blob, text=excluded.text",
        (chunk_id, file_path, media_type, source_type, vector.tobytes(), text),
    )
    conn.commit()


def save_image_embedding(conn: sqlite3.Connection, file_path: str, media_type: str, vector: np.ndarray, source_type: str = "image", metadata: Optional[Dict[str, Any]] = None) -> None:
    conn.execute(
        "INSERT INTO image_embeddings(file_path, media_type, vector_blob, source_type, metadata_json) VALUES (?, ?, ?, ?, ?)",
        (file_path, media_type, vector.tobytes(), source_type, json.dumps(metadata or {}, ensure_ascii=False)),
    )
    conn.commit()


def save_face_embedding(conn: sqlite3.Connection, file_path: str, source_file: str, person_id: str, vector: np.ndarray, timestamp: Optional[float] = None, frame_path: Optional[str] = None, metadata: Optional[Dict[str, Any]] = None) -> None:
    conn.execute(
        "INSERT INTO face_embeddings(file_path, source_file, person_id, embedding, timestamp, frame_path, metadata_json) VALUES (?, ?, ?, ?, ?, ?, ?)",
        (file_path, source_file, person_id, vector.tobytes(), timestamp, frame_path, json.dumps(metadata or {}, ensure_ascii=False)),
    )
    conn.commit()


def set_index_status(conn: sqlite3.Connection, file_path: str, status: str, message: str) -> None:
    conn.execute(
        "INSERT INTO indexing_status(file_path, status, message, updated_at) VALUES (?, ?, ?, ?) ON CONFLICT(file_path) DO UPDATE SET status=excluded.status, message=excluded.message, updated_at=excluded.updated_at",
        (file_path, status, message, __import__("time").time()),
    )
    conn.commit()


def fetch_media_record(conn: sqlite3.Connection, file_path: str) -> Optional[sqlite3.Row]:
    return conn.execute("SELECT * FROM media_files WHERE file_path = ?", (file_path,)).fetchone()


def fetch_text_chunks(conn: sqlite3.Connection, file_path: Optional[str] = None, media_type: Optional[str] = None) -> List[sqlite3.Row]:
    sql = "SELECT * FROM text_chunks"
    filters: List[str] = []
    params: List[Any] = []
    if file_path:
        filters.append("file_path = ?")
        params.append(file_path)
    if media_type:
        filters.append("media_type = ?")
        params.append(media_type)
    if filters:
        sql += " WHERE " + " AND ".join(filters)
    sql += " ORDER BY id"
    return conn.execute(sql, params).fetchall()


def fetch_keyword_rows(conn: sqlite3.Connection, query: str) -> List[Dict[str, Any]]:
    like_query = f"%{query}%"
    rows = conn.execute("SELECT * FROM text_chunks WHERE text LIKE ? ORDER BY id", (like_query,)).fetchall()
    return [dict(row) for row in rows]


def fetch_all_text_embeddings(conn: sqlite3.Connection) -> List[sqlite3.Row]:
    return conn.execute("SELECT chunk_id, file_path, media_type, source_type, vector_blob, text FROM text_embeddings ORDER BY id").fetchall()


def fetch_all_image_embeddings(conn: sqlite3.Connection) -> List[sqlite3.Row]:
    return conn.execute("SELECT id, file_path, media_type, vector_blob, source_type, metadata_json FROM image_embeddings ORDER BY id").fetchall()


def close(conn: sqlite3.Connection) -> None:
    conn.close()
