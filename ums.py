from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

from ums_raw.build_index import index_path
from ums_raw.database import init_db
from ums_raw.rag_answer import extractive_answer, local_answer
from ums_raw.rag_retrieve import retrieve
from ums_raw.search_audio import search_audio_query
from ums_raw.search_hybrid import hybrid_search
from ums_raw.search_image import search_image_query
from ums_raw.search_keyword import keyword_search
from ums_raw.search_object import search_objects
from ums_raw.search_person import search_person_query
from ums_raw.search_timeline import timeline_search
from ums_raw.search_vector import vector_search
from ums_raw.search_video import search_video_query
from ums_raw.similar_file import similar_file
from ums_raw.utils import normalize_path, simple_json_dump


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Universal Media Search raw toolkit")
    subparsers = parser.add_subparsers(dest="command", required=True)

    index_parser = subparsers.add_parser("index", help="Index a directory")
    index_parser.add_argument("path")
    index_parser.add_argument("--force", action="store_true")

    search_parser = subparsers.add_parser("search", help="Run a search")
    search_parser.add_argument("query")
    search_parser.add_argument("--mode", choices=["keyword", "vector", "hybrid"], default="hybrid")
    search_parser.add_argument("--type", dest="media_type")
    search_parser.add_argument("--json", action="store_true")

    retrieve_parser = subparsers.add_parser("retrieve", help="Retrieve evidence")
    retrieve_parser.add_argument("query")
    retrieve_parser.add_argument("--json", action="store_true")

    ask_parser = subparsers.add_parser("ask", help="Ask a question")
    ask_parser.add_argument("question")
    ask_parser.add_argument("--mode", choices=["extractive", "local"], default="extractive")
    ask_parser.add_argument("--json", action="store_true")

    chat_parser = subparsers.add_parser("chat", help="Chat loop")

    search_image_parser = subparsers.add_parser("search-image", help="Search with an image")
    search_image_parser.add_argument("image")
    search_image_parser.add_argument("--json", action="store_true")

    search_audio_parser = subparsers.add_parser("search-audio", help="Search with an audio query")
    search_audio_parser.add_argument("audio")
    search_audio_parser.add_argument("--json", action="store_true")

    search_video_parser = subparsers.add_parser("search-video", help="Search with a video query")
    search_video_parser.add_argument("video")
    search_video_parser.add_argument("--json", action="store_true")

    similar_parser = subparsers.add_parser("similar", help="Find similar file")
    similar_parser.add_argument("file")
    similar_parser.add_argument("--json", action="store_true")

    object_parser = subparsers.add_parser("find-object", help="Find object labels")
    object_parser.add_argument("label")
    object_parser.add_argument("--file", dest="file_path")
    object_parser.add_argument("--json", action="store_true")

    person_parser = subparsers.add_parser("find-person", help="Find similar person reference")
    person_parser.add_argument("reference")
    person_parser.add_argument("--json", action="store_true")

    timeline_parser = subparsers.add_parser("timeline", help="Timeline merge search")
    timeline_parser.add_argument("video")
    timeline_parser.add_argument("--json", action="store_true")

    status_parser = subparsers.add_parser("status", help="Show status")
    return parser


def print_results(results: List[Dict[str, Any]], json_mode: bool = False) -> None:
    if json_mode:
        print(simple_json_dump(results))
        return
    for item in results:
        text = str(item.get("text") or item.get("matched_text") or item.get("transcript") or "")
        print(f"{item.get('file')} | {item.get('media_type')} | {item.get('source_type')} | score={item.get('score')} | {text[:180]}")


def handle_index(args: argparse.Namespace) -> int:
    result = index_path(args.path, force=args.force)
    print(json.dumps(result, indent=2))
    return 0


def handle_search(args: argparse.Namespace) -> int:
    if args.mode == "keyword":
        results = keyword_search(args.query, media_type=args.media_type)
    elif args.mode == "vector":
        results = vector_search(args.query, media_type=args.media_type)
    else:
        results = hybrid_search(args.query, media_type=args.media_type)
    print_results(results, json_mode=args.json)
    return 0


def handle_retrieve(args: argparse.Namespace) -> int:
    results = retrieve(args.query)
    print_results(results, json_mode=args.json)
    return 0


def handle_ask(args: argparse.Namespace) -> int:
    evidence = retrieve(args.question)
    answer = extractive_answer(args.question, evidence) if args.mode == "extractive" else local_answer(args.question, evidence)
    if args.json:
        print(simple_json_dump({"answer": answer, "evidence": evidence}))
    else:
        print(answer)
    return 0


def handle_search_image(args: argparse.Namespace) -> int:
    results = search_image_query(args.image)
    print_results(results, json_mode=args.json)
    return 0


def handle_search_audio(args: argparse.Namespace) -> int:
    results = search_audio_query(args.audio)
    print_results(results, json_mode=args.json)
    return 0


def handle_search_video(args: argparse.Namespace) -> int:
    results = search_video_query(args.video)
    print_results(results, json_mode=args.json)
    return 0


def handle_similar(args: argparse.Namespace) -> int:
    results = similar_file(args.file)
    print_results(results, json_mode=args.json)
    return 0


def handle_find_object(args: argparse.Namespace) -> int:
    results = search_objects(args.label, args.file_path)
    print_results(results, json_mode=args.json)
    return 0


def handle_find_person(args: argparse.Namespace) -> int:
    results = search_person_query(args.reference)
    print_results(results, json_mode=args.json)
    return 0


def handle_timeline(args: argparse.Namespace) -> int:
    results = timeline_search(args.video)
    print_results(results, json_mode=args.json)
    return 0


def handle_status(args: argparse.Namespace) -> int:
    conn = init_db()
    rows = conn.execute("SELECT file_path, indexing_status, indexing_error FROM media_files ORDER BY file_path LIMIT 20").fetchall()
    conn.close()
    for row in rows:
        print(row["file_path"], row["indexing_status"], row["indexing_error"] or "")
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "index":
        return handle_index(args)
    if args.command == "search":
        return handle_search(args)
    if args.command == "retrieve":
        return handle_retrieve(args)
    if args.command == "ask":
        return handle_ask(args)
    if args.command == "chat":
        print("Chat loop is available as a simple repeated prompt loop.")
        while True:
            try:
                question = input("Question> ")
            except EOFError:
                break
            if not question.strip():
                continue
            evidence = retrieve(question)
            print(extractive_answer(question, evidence))
        return 0
    if args.command == "search-image":
        return handle_search_image(args)
    if args.command == "search-audio":
        return handle_search_audio(args)
    if args.command == "search-video":
        return handle_search_video(args)
    if args.command == "similar":
        return handle_similar(args)
    if args.command == "find-object":
        return handle_find_object(args)
    if args.command == "find-person":
        return handle_find_person(args)
    if args.command == "timeline":
        return handle_timeline(args)
    if args.command == "status":
        return handle_status(args)
    parser.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
