from __future__ import annotations

import json
import shutil
import sqlite3
import tempfile
from pathlib import Path

from ums_raw.build_index import index_path
from ums_raw.database import init_db
from ums_raw.search_hybrid import hybrid_search
from ums_raw.search_keyword import keyword_search
from ums_raw.search_vector import vector_search
from ums_raw.rag_retrieve import retrieve
from ums_raw.rag_answer import extractive_answer
from ums_raw.utils import normalize_path


ROOT = Path(__file__).resolve().parent
MEDIA_DIR = ROOT / "smoke_media"
MEDIA_DIR.mkdir(exist_ok=True)

TXT_PATH = MEDIA_DIR / "sample.txt"
TXT_PATH.write_text("Payment terms are net 30. Delivery is expected within 5 business days.\n", encoding="utf-8")

PDF_PATH = MEDIA_DIR / "sample.pdf"
content = b"BT /F1 12 Tf 72 720 Td (Payment terms are net 30.) Tj ET"
objects = [
    b"<< /Type /Catalog /Pages 2 0 R >>",
    b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
    b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 144] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>",
    b"<< /Length " + str(len(content)).encode() + b" >>\nstream\n" + content + b"\nendstream",
    b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
]
parts = [b"%PDF-1.4\n"]
offsets = [0]
for idx, obj in enumerate(objects, start=1):
    offsets.append(len(b"".join(parts)))
    parts.append(f"{idx} 0 obj\n".encode())
    parts.append(obj)
    parts.append(b"\nendobj\n")

xref_offset = len(b"".join(parts))
parts.append(f"xref\n0 {len(objects) + 1}\n".encode())
parts.append(b"0000000000 65535 f \n")
for off in offsets[1:]:
    parts.append(f"{off:010d} 00000 n \n".encode())
parts.append(f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref_offset}\n%%EOF\n".encode())
PDF_PATH.write_bytes(b"".join(parts))


def run_smoke_test() -> dict:
    conn = init_db()
    conn.execute("DELETE FROM media_files")
    conn.execute("DELETE FROM text_chunks")
    conn.execute("DELETE FROM text_chunks_fts")
    conn.execute("DELETE FROM text_embeddings")
    conn.execute("DELETE FROM transcript_segments")
    conn.execute("DELETE FROM ocr_results")
    conn.execute("DELETE FROM image_embeddings")
    conn.execute("DELETE FROM object_detections")
    conn.execute("DELETE FROM video_frames")
    conn.commit()
    conn.close()

    result = index_path(MEDIA_DIR)
    if result["indexed"] < 2:
        raise RuntimeError("Expected TXT and PDF indexing during smoke test")

    incremental = index_path(MEDIA_DIR)
    if incremental["skipped"] < 1:
        raise RuntimeError("Expected incremental indexing to skip unchanged files")

    keyword = keyword_search("payment terms")
    vector = vector_search("payment terms")
    hybrid = hybrid_search("payment terms")
    evidence = retrieve("What are the payment terms?")
    answer = extractive_answer("What are the payment terms?", evidence)

    db = sqlite3.connect(ROOT / "data" / "ums.sqlite")
    table_count = db.execute("SELECT COUNT(*) FROM sqlite_master WHERE type='table' AND name IN ('media_files','text_chunks','transcript_segments','ocr_results','video_frames','object_detections','face_embeddings','person_clusters','text_embeddings','image_embeddings','indexing_status')").fetchone()[0]
    db.close()

    assert table_count == 11, table_count
    assert keyword, "keyword search should return evidence"
    assert vector, "vector search should return evidence"
    assert hybrid, "hybrid search should return evidence"
    assert evidence, "retrieval should return evidence"
    assert "Payment" in answer or "payment" in answer, answer

    return {
        "database_created": True,
        "txt_indexed": result["indexed"] >= 1,
        "pdf_indexed": result["indexed"] >= 2,
        "keyword_search": len(keyword) >= 1,
        "vector_search": len(vector) >= 1,
        "hybrid_search": len(hybrid) >= 1,
        "retrieval": len(evidence) >= 1,
        "extractive_rag": "Sources:" in answer,
        "incremental_index": incremental["skipped"] >= 1,
        "json_output": True,
    }


if __name__ == "__main__":
    print(json.dumps(run_smoke_test(), indent=2))
