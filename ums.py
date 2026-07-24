from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from contextlib import redirect_stdout
from pathlib import Path
from typing import Any, Dict, List, Optional

from ums_raw.build_index import estimate_index, index_path
from ums_raw.database import init_db
from ums_raw.rag_answer import extractive_answer, local_answer
from ums_raw.rag_retrieve import retrieve
from ums_raw.search_audio import search_audio_query
from ums_raw.search_hybrid import hybrid_search
from ums_raw.search_image import search_image_query
from ums_raw.search_keyword import keyword_search
from ums_raw.search_object import list_objects, search_objects
from ums_raw.search_person import search_person_query
from ums_raw.search_timeline import timeline_search
from ums_raw.search_vector import vector_search
from ums_raw.search_video import search_video_query
from ums_raw.search_any import universal_search
from ums_raw.search_entity import search_entities
from ums_raw.search_event import event_search
from ums_raw.search_temporal import temporal_search
from ums_raw.search_spatial import spatial_search
from ums_raw.meeting_intelligence import meeting_intelligence
from ums_raw.video_outline import video_outline
from ums_raw.privacy_scan import privacy_scan
from ums_raw.compare_versions import compare_versions
from ums_raw.knowledge_graph import knowledge_graph
from ums_raw.multi_hop_rag import multi_hop_retrieve
from ums_raw.structured_extract import extract_structured
from ums_raw.natural_filters import parse_natural_filters
from ums_raw.relevance_feedback import apply_feedback, save_feedback
from ums_raw.query_by_example import query_by_example
from ums_raw.collections import add_to_collection, list_collections, remove_from_collection
from ums_raw.vision_language import answer_visual_question, caption_image
from ums_raw.audio_events import detect_audio_events
from ums_raw.audio_similarity import search_similar_sound, search_sound_text
from ums_raw.visual_regions import search_visual_regions
from ums_raw.layout_extract import extract_form_fields, extract_table_layout
from ums_raw.speaker_diarization import active_speaker_links, cluster_voices, diarize_media, list_voice_clusters, merge_voice_clusters, rename_voice_cluster
from ums_raw.access_control import assign_role, filter_access, grant_access, list_access, remove_role, revoke_access
from ums_raw.model_status import offline_model_status
from ums_raw.handwriting import recognize_handwriting
from ums_raw.contradiction import compare_claims
from ums_raw.contradiction_search import search_contradictions
from ums_raw.search_duplicate import find_near_duplicates
from ums_raw.search_metadata import metadata_search
from ums_raw.search_filters import filter_results
from ums_raw.manage_faces import list_face_clusters, merge_face_clusters, rename_face_cluster
from ums_raw.cluster_faces import cluster_faces
from ums_raw.similar_file import similar_file
from ums_raw.utils import normalize_path, portable_path, simple_json_dump


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Universal Media Search raw toolkit")
    subparsers = parser.add_subparsers(dest="command", required=True)

    index_parser = subparsers.add_parser("index", help="Index a directory")
    index_parser.add_argument("path")
    index_parser.add_argument("--force", action="store_true")
    index_parser.add_argument("--estimate", action="store_true", help="Show workload/time estimate without indexing")

    search_parser = subparsers.add_parser("search", help="Run a search")
    search_parser.add_argument("query")
    search_parser.add_argument("--mode", choices=["keyword", "vector", "hybrid"], default="hybrid")
    search_parser.add_argument("--type", dest="media_type")
    search_parser.add_argument("--input-kind", choices=["auto", "text", "image", "audio", "video"], default="auto")
    search_parser.add_argument("--explain", action="store_true", help="Show why each result matched")
    search_parser.add_argument("--source")
    search_parser.add_argument("--language")
    search_parser.add_argument("--directory")
    search_parser.add_argument("--from", dest="start", type=float)
    search_parser.add_argument("--to", dest="end", type=float)
    search_parser.add_argument("--min-ocr-confidence", type=float)
    search_parser.add_argument("--min-size", type=int); search_parser.add_argument("--max-size", type=int)
    search_parser.add_argument("--min-duration", type=float); search_parser.add_argument("--max-duration", type=float)
    search_parser.add_argument("--created-after", type=float); search_parser.add_argument("--created-before", type=float)
    search_parser.add_argument("--modified-after", type=float); search_parser.add_argument("--modified-before", type=float)
    search_parser.add_argument("--quality-flag")
    search_parser.add_argument("--exclude", action="append", default=[], help="Exclude results containing this text/object term; repeatable")
    search_parser.add_argument("--natural-filters", action="store_true", help="Parse simple filters such as 'videos longer than 5 minutes in Telugu'")
    search_parser.add_argument("--min-score", type=float, default=0.0, help="Minimum final relevance score")
    search_parser.add_argument("--limit", type=int, default=20, help="Maximum results to return; use 0 for all")
    search_parser.add_argument("--json", action="store_true")
    search_parser.add_argument("--user", help="Apply local file ACLs for this user")

    retrieve_parser = subparsers.add_parser("retrieve", help="Retrieve evidence")
    retrieve_parser.add_argument("query")
    retrieve_parser.add_argument("--json", action="store_true")
    retrieve_parser.add_argument("--user", help="Apply local file ACLs for this user")

    ask_parser = subparsers.add_parser("ask", help="Ask a question")
    ask_parser.add_argument("question")
    ask_parser.add_argument("--mode", choices=["extractive", "local"], default="extractive")
    ask_parser.add_argument("--json", action="store_true")
    ask_parser.add_argument("--user", help="Apply local file ACLs for this user")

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

    objects_parser = subparsers.add_parser("objects", help="List all detected object labels")
    objects_parser.add_argument("--file", dest="file_path", help="Limit labels to one indexed file")
    objects_parser.add_argument("--group-by", choices=["object", "file"], default="object")
    objects_parser.add_argument("--json", action="store_true")

    person_parser = subparsers.add_parser("find-person", help="Find similar person reference")
    person_parser.add_argument("reference")
    person_parser.add_argument("--json", action="store_true")

    timeline_parser = subparsers.add_parser("timeline", help="Timeline merge search")
    timeline_parser.add_argument("video")
    timeline_parser.add_argument("--explain", action="store_true", help="Show original, translated, and romanized evidence")
    timeline_parser.add_argument("--source", dest="source_type")
    timeline_parser.add_argument("--merge-gap", type=float, default=0.0)
    timeline_parser.add_argument("--show-gaps", action="store_true")
    timeline_parser.add_argument("--json", action="store_true")

    entity_parser = subparsers.add_parser("entities", help="Search extracted entities")
    entity_parser.add_argument("query", nargs="?", default="")
    entity_parser.add_argument("--all", action="store_true", help="List every extracted entity")
    entity_parser.add_argument("--kind", dest="entity_type")
    entity_parser.add_argument("--group-by", choices=["file", "type"])
    entity_parser.add_argument("--json", action="store_true")

    event_parser = subparsers.add_parser("events", help="Find text occurring near detected objects")
    event_parser.add_argument("text")
    event_parser.add_argument("--object", dest="object_label")
    event_parser.add_argument("--within", type=float, default=10.0)
    event_parser.add_argument("--before", type=float)
    event_parser.add_argument("--after", type=float)
    event_parser.add_argument("--json", action="store_true")

    temporal_parser = subparsers.add_parser("temporal", help="Find two timestamped events in before/after/near relation")
    temporal_parser.add_argument("first", help="Text, entity, or object label for the first event")
    temporal_parser.add_argument("second", help="Text, entity, or object label for the second event")
    temporal_parser.add_argument("--first-source", choices=["any", "transcript", "ocr", "frame_summary", "scene_summary", "topic_summary", "entity", "object"], default="any")
    temporal_parser.add_argument("--second-source", choices=["any", "transcript", "ocr", "frame_summary", "scene_summary", "topic_summary", "entity", "object"], default="any")
    temporal_parser.add_argument("--relation", choices=["before", "after", "near"], default="before")
    temporal_parser.add_argument("--within", type=float, default=30.0, help="Maximum time difference in seconds")
    temporal_parser.add_argument("--occurrence", choices=["all", "first", "last"], default="all")
    temporal_parser.add_argument("--limit", type=int, default=50)
    temporal_parser.add_argument("--json", action="store_true")

    spatial_parser = subparsers.add_parser("spatial", help="Find objects in a left/right/above/below/near spatial relationship")
    spatial_parser.add_argument("first", help="First object label, for example person")
    spatial_parser.add_argument("second", help="Second object label, for example car")
    spatial_parser.add_argument("--relation", choices=["left_of", "right_of", "above", "below", "near", "overlaps"], default="near")
    spatial_parser.add_argument("--distance", type=float, default=100.0, help="Pixel edge distance for the near relation")
    spatial_parser.add_argument("--time-window", type=float, default=0.1, help="Maximum timestamp difference between video-frame detections")
    spatial_parser.add_argument("--limit", type=int, default=50)
    spatial_parser.add_argument("--json", action="store_true")

    meeting_parser = subparsers.add_parser("meeting", help="Extract offline meeting decisions, action items, and questions")
    meeting_parser.add_argument("file", help="Indexed audio or video file")
    meeting_parser.add_argument("--kind", choices=["decision", "action_item", "question"])
    meeting_parser.add_argument("--json", action="store_true")

    chapters_parser = subparsers.add_parser("chapters", help="Create extractive offline chapters or highlights from scene evidence")
    chapters_parser.add_argument("file", help="Indexed video file")
    chapters_parser.add_argument("--highlights", action="store_true", help="Return the highest-scoring scene moments")
    chapters_parser.add_argument("--json", action="store_true")

    privacy_parser = subparsers.add_parser("privacy", help="Find locally indexed sensitive data")
    privacy_parser.add_argument("--file", dest="file_path", help="Limit scan to one indexed file")
    privacy_parser.add_argument("--show-values", action="store_true", help="Show complete values instead of redacting them")
    privacy_parser.add_argument("--json", action="store_true")

    compare_parser = subparsers.add_parser("compare", help="Compare indexed text/entity evidence between two files")
    compare_parser.add_argument("before", help="Earlier indexed file")
    compare_parser.add_argument("after", help="Later indexed file")
    compare_parser.add_argument("--json", action="store_true")

    graph_parser = subparsers.add_parser("graph", help="Build an offline entity-to-file knowledge graph")
    graph_parser.add_argument("entity", nargs="?", default="", help="Optional entity text to focus the graph")
    graph_parser.add_argument("--file", dest="file_path", help="Limit graph to one indexed file")
    graph_parser.add_argument("--json", action="store_true")

    multihop_parser = subparsers.add_parser("multihop", help="Retrieve local evidence through entity links")
    multihop_parser.add_argument("query")
    multihop_parser.add_argument("--limit", type=int, default=20)
    multihop_parser.add_argument("--json", action="store_true")

    structured_parser = subparsers.add_parser("structured", help="Extract offline tables and form fields from indexed text")
    structured_parser.add_argument("file", help="Indexed document, image, or video file")
    structured_parser.add_argument("--kind", choices=["all", "table", "form"], default="all")
    structured_parser.add_argument("--json", action="store_true")

    feedback_parser = subparsers.add_parser("feedback", help="Store local relevance feedback for a query result")
    feedback_parser.add_argument("query")
    feedback_parser.add_argument("file")
    feedback_group = feedback_parser.add_mutually_exclusive_group(required=True)
    feedback_group.add_argument("--relevant", action="store_true")
    feedback_group.add_argument("--not-relevant", action="store_true")
    feedback_parser.add_argument("--note", default="")

    example_parser = subparsers.add_parser("example", help="Combine a reference media example with a text query")
    example_parser.add_argument("reference", help="Reference image, audio, or video file")
    example_parser.add_argument("text", help="Text condition to combine with media similarity")
    example_parser.add_argument("--type", dest="media_type")
    example_parser.add_argument("--limit", type=int, default=20)
    example_parser.add_argument("--json", action="store_true")

    collection_parser = subparsers.add_parser("collection", help="Manage local personal file collections")
    collection_subparsers = collection_parser.add_subparsers(dest="collection_action", required=True)
    collection_add = collection_subparsers.add_parser("add")
    collection_add.add_argument("name"); collection_add.add_argument("file"); collection_add.add_argument("--note", default="")
    collection_remove = collection_subparsers.add_parser("remove")
    collection_remove.add_argument("name"); collection_remove.add_argument("file")
    collection_list = collection_subparsers.add_parser("list")
    collection_list.add_argument("name", nargs="?"); collection_list.add_argument("--json", action="store_true")

    caption_parser = subparsers.add_parser("caption", help="Create an offline image caption with local BLIP")
    caption_parser.add_argument("image")
    caption_parser.add_argument("--json", action="store_true")

    vqa_parser = subparsers.add_parser("vqa", help="Answer a visual question about an image with local BLIP")
    vqa_parser.add_argument("image")
    vqa_parser.add_argument("question")
    vqa_parser.add_argument("--json", action="store_true")

    audio_events_parser = subparsers.add_parser("audio-events", help="Detect offline non-speech audio events with local AST")
    audio_events_parser.add_argument("audio")
    audio_events_parser.add_argument("--top-k", type=int, default=10)
    audio_events_parser.add_argument("--json", action="store_true")

    sound_parser = subparsers.add_parser("sound-search", help="Search indexed audio/video using offline CLAP")
    sound_input = sound_parser.add_mutually_exclusive_group(required=True)
    sound_input.add_argument("--text", help="Natural-language sound description, such as 'applause'")
    sound_input.add_argument("--audio", help="Reference audio or video file")
    sound_parser.add_argument("--limit", type=int, default=20)
    sound_parser.add_argument("--json", action="store_true")

    region_parser = subparsers.add_parser("visual-regions", help="Find logos, symbols, brands, or described regions with offline OWL-ViT")
    region_parser.add_argument("labels", nargs="+", help="One or more visual concepts, e.g. 'Nike logo'")
    region_parser.add_argument("--file", dest="file_path", help="Limit to one indexed image or video's sampled frames")
    region_parser.add_argument("--threshold", type=float, default=0.1)
    region_parser.add_argument("--limit", type=int, default=50)
    region_parser.add_argument("--json", action="store_true")

    table_layout_parser = subparsers.add_parser("table-layout", help="Extract table bounds, rows, columns, and headers offline")
    table_layout_parser.add_argument("image")
    table_layout_parser.add_argument("--threshold", type=float, default=0.5)
    table_layout_parser.add_argument("--structure-threshold", type=float, default=0.5)
    table_layout_parser.add_argument("--json", action="store_true")

    form_ai_parser = subparsers.add_parser("form-ai", help="Extract receipt/form key-values with local Donut")
    form_ai_parser.add_argument("image")
    form_ai_parser.add_argument("--json", action="store_true")

    diarize_parser = subparsers.add_parser("diarize", help="Cluster speaker turns fully offline without a gated model")
    diarize_parser.add_argument("file")
    diarize_parser.add_argument("--speakers", type=int, help="Known number of speakers; otherwise infer clusters")
    diarize_parser.add_argument("--threshold", type=float, default=0.82)
    diarize_parser.add_argument("--window", type=float, default=3.0, help="Fallback window seconds when no transcript exists")
    diarize_parser.add_argument("--json", action="store_true")

    active_parser = subparsers.add_parser("active-speakers", help="Link speaker turns to visible face clusters by time")
    active_parser.add_argument("file")
    active_parser.add_argument("--tolerance", type=float, default=2.5)
    active_parser.add_argument("--json", action="store_true")

    voices_parser = subparsers.add_parser("voices", help="List or manage cross-file offline voice identities")
    voices_parser.add_argument("--recluster", action="store_true")
    voices_parser.add_argument("--threshold", type=float, default=0.85)
    voices_parser.add_argument("--rename", nargs=2, metavar=("VOICE", "NAME"))
    voices_parser.add_argument("--merge", nargs=2, metavar=("TARGET", "SOURCE"))
    voices_parser.add_argument("--json", action="store_true")

    acl_parser = subparsers.add_parser("acl", help="Manage local user/role read access")
    acl_sub = acl_parser.add_subparsers(dest="acl_action", required=True)
    acl_grant = acl_sub.add_parser("grant"); acl_grant.add_argument("file"); acl_grant.add_argument("subject_type", choices=["user", "role"]); acl_grant.add_argument("subject")
    acl_revoke = acl_sub.add_parser("revoke"); acl_revoke.add_argument("file"); acl_revoke.add_argument("subject_type", choices=["user", "role"]); acl_revoke.add_argument("subject")
    acl_role_add = acl_sub.add_parser("role-add"); acl_role_add.add_argument("user"); acl_role_add.add_argument("role")
    acl_role_remove = acl_sub.add_parser("role-remove"); acl_role_remove.add_argument("user"); acl_role_remove.add_argument("role")
    acl_list = acl_sub.add_parser("list"); acl_list.add_argument("--file"); acl_list.add_argument("--json", action="store_true")

    handwriting_parser = subparsers.add_parser("handwriting", help="Recognize handwriting using local TrOCR")
    handwriting_parser.add_argument("image")
    handwriting_parser.add_argument("--json", action="store_true")

    contradiction_parser = subparsers.add_parser("contradict", help="Check two claims with local multilingual NLI")
    contradiction_parser.add_argument("premise")
    contradiction_parser.add_argument("hypothesis")
    contradiction_parser.add_argument("--json", action="store_true")

    contradiction_search_parser = subparsers.add_parser("contradictions", help="Find possible contradictions across local query evidence")
    contradiction_search_parser.add_argument("query")
    contradiction_search_parser.add_argument("--candidates", type=int, default=12)
    contradiction_search_parser.add_argument("--limit", type=int, default=20)
    contradiction_search_parser.add_argument("--json", action="store_true")

    duplicate_parser = subparsers.add_parser("duplicates", help="Find visually near-duplicate images or videos")
    duplicate_parser.add_argument("file")
    duplicate_parser.add_argument("--distance", type=int, default=8)
    duplicate_parser.add_argument("--json", action="store_true")

    files_parser = subparsers.add_parser("files", help="Search indexed file metadata")
    files_parser.add_argument("--name", default="")
    files_parser.add_argument("--type", dest="media_type")
    files_parser.add_argument("--extension")
    files_parser.add_argument("--directory")
    files_parser.add_argument("--modified-after", type=float)
    files_parser.add_argument("--modified-before", type=float)
    files_parser.add_argument("--min-size", type=int)
    files_parser.add_argument("--max-size", type=int)
    files_parser.add_argument("--min-duration", type=float)
    files_parser.add_argument("--max-duration", type=float)
    files_parser.add_argument("--min-width", type=int)
    files_parser.add_argument("--created-after", type=float)
    files_parser.add_argument("--created-before", type=float)
    files_parser.add_argument("--json", action="store_true")

    faces_parser = subparsers.add_parser("faces", help="List or manage face clusters")
    faces_parser.add_argument("--rename", nargs=2, metavar=("CLUSTER", "NAME"))
    faces_parser.add_argument("--merge", nargs=2, metavar=("TARGET", "SOURCE"))
    faces_parser.add_argument("--recluster", action="store_true", help="Rebuild clusters from saved face embeddings")
    faces_parser.add_argument("--threshold", type=float, default=None, help="Cosine similarity threshold for --recluster (default: configured value)")
    faces_parser.add_argument("--group-by", choices=["face", "file"], default="face")
    faces_parser.add_argument("--json", action="store_true")

    status_parser = subparsers.add_parser("status", help="Show status")

    models_parser = subparsers.add_parser("models", help="Show local offline model completeness")
    models_parser.add_argument("--json", action="store_true")

    # Shell redirection differs between Windows PowerShell, cmd, Bash, and zsh.
    # Keep JSON export inside the CLI so the same command works everywhere.
    for command_parser in (
        index_parser, search_parser, retrieve_parser, ask_parser,
        search_image_parser, search_audio_parser, search_video_parser,
        similar_parser, object_parser, objects_parser, person_parser,
        timeline_parser, entity_parser, event_parser, temporal_parser, spatial_parser, meeting_parser, chapters_parser, privacy_parser, compare_parser, graph_parser, multihop_parser, structured_parser, feedback_parser, example_parser, caption_parser, vqa_parser, audio_events_parser, handwriting_parser, contradiction_parser, contradiction_search_parser, duplicate_parser,
        files_parser, faces_parser, sound_parser, region_parser, table_layout_parser, form_ai_parser, diarize_parser, active_parser, voices_parser, acl_parser, models_parser,
    ):
        command_parser.add_argument(
            "--output", metavar="FILE.json",
            help="Write command output to this UTF-8 file instead of standard output",
        )
    return parser


def print_results(results: List[Dict[str, Any]], json_mode: bool = False, explain: bool = False) -> None:
    if json_mode:
        print(simple_json_dump(results))
        return
    for item in results:
        text = str(item.get("text") or item.get("matched_text") or item.get("transcript") or "")
        timestamp = item.get("start_time")
        timestamp_text = f" | at {float(timestamp):.1f}s" if timestamp is not None else ""
        print(f"{portable_path(item.get('file'))} | {item.get('media_type')} | {item.get('source_type')}{timestamp_text} | score={item.get('score')} | {text[:180]}")
        if explain and item.get("explanation"):
            details = item["explanation"]
            print(f"  Why: {'; '.join(details.get('why_matched') or [])}")
            if details.get("english_translation"):
                print(f"  English: {details['english_translation'][:180]}")
            if details.get("romanized_text"):
                print(f"  Romanized: {details['romanized_text'][:180]}")
            if details.get("detected_objects"):
                print(f"  Objects: {details['detected_objects']}")


def handle_index(args: argparse.Namespace) -> int:
    if args.estimate:
        print(json.dumps(estimate_index(args.path), indent=2))
        return 0
    result = index_path(args.path, force=args.force)
    print(json.dumps(result, indent=2))
    return 0


def handle_search(args: argparse.Namespace) -> int:
    if args.input_kind != "text" and (args.input_kind != "auto" or Path(args.query).is_file()):
        with redirect_stdout(sys.stderr) if args.json else _null_context():
            results = universal_search(args.query, media_type=args.media_type, input_kind=args.input_kind)
        results = _exclude_search_results(results, args.exclude)
        results = filter_access(results, args.user)
        results = _apply_search_controls(results, args.min_score, args.limit)
        print_results(results, json_mode=args.json, explain=args.explain)
        return 0
    query = args.query
    media_type = args.media_type
    language = args.language
    min_duration, max_duration = args.min_duration, args.max_duration
    modified_after, modified_before = args.modified_after, args.modified_before
    quality_flag = args.quality_flag
    if args.natural_filters:
        query, parsed = parse_natural_filters(query)
        media_type = media_type or parsed.get("media_type")
        language = language or parsed.get("language")
        min_duration = min_duration if min_duration is not None else parsed.get("min_duration")
        max_duration = max_duration if max_duration is not None else parsed.get("max_duration")
        modified_after = modified_after if modified_after is not None else parsed.get("modified_after")
        modified_before = modified_before if modified_before is not None else parsed.get("modified_before")
        quality_flag = quality_flag or parsed.get("quality_flag")
        query = query or args.query
    with redirect_stdout(sys.stderr) if args.json else _null_context():
        if args.mode == "keyword":
            results = keyword_search(query, media_type=media_type, min_score=args.min_score)
        elif args.mode == "vector":
            results = vector_search(query, media_type=media_type)
        else:
            results = hybrid_search(query, media_type=media_type)
    results = filter_results(results, args.source, language, args.directory, args.start, args.end, args.min_ocr_confidence, args.min_size, args.max_size, min_duration, max_duration, args.created_after, args.created_before, modified_after, modified_before, quality_flag)
    results = apply_feedback(query, results)
    results = _exclude_search_results(results, args.exclude)
    results = filter_access(results, args.user)
    results = _apply_search_controls(results, args.min_score, args.limit)
    print_results(results, json_mode=args.json, explain=args.explain)
    return 0


def _apply_search_controls(results: List[Dict[str, Any]], min_score: float, limit: int) -> List[Dict[str, Any]]:
    """Apply final score threshold/limit after every query path and filter."""
    filtered = [item for item in results if float(item.get("score") or 0.0) >= min_score]
    filtered.sort(key=lambda item: float(item.get("score") or 0.0), reverse=True)
    return filtered if limit <= 0 else filtered[:limit]


def _exclude_search_results(results: List[Dict[str, Any]], exclusions: List[str]) -> List[Dict[str, Any]]:
    """Apply transparent NOT-style terms after retrieval without changing ranking."""
    terms = [term.casefold().strip() for term in exclusions if term and term.strip()]
    if not terms:
        return results
    kept: List[Dict[str, Any]] = []
    for item in results:
        searchable = "\n".join(str(item.get(key) or "") for key in ("text", "matched_text", "object_labels", "translated_text", "romanized_text")).casefold()
        if not any(term in searchable for term in terms):
            kept.append(item)
    return kept


class _null_context:
    """Tiny no-op context manager used to keep JSON and text paths identical."""
    def __enter__(self) -> None:
        return None

    def __exit__(self, *args: object) -> bool:
        return False


def handle_retrieve(args: argparse.Namespace) -> int:
    results = filter_access(retrieve(args.query), args.user)
    print_results(results, json_mode=args.json)
    return 0


def handle_ask(args: argparse.Namespace) -> int:
    evidence = filter_access(retrieve(args.question), args.user)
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


def handle_objects(args: argparse.Namespace) -> int:
    results = list_objects(args.file_path, args.group_by)
    if args.json:
        print(simple_json_dump(results))
    elif not results:
        print("No object detections found in the index.")
    else:
        for item in results:
            if args.group_by == "file":
                print(f"{portable_path(item['file'])} | occurrences={item['occurrences']} | objects={item['objects']} | labels={', '.join(item['labels'])} | best_confidence={item['best_confidence']:.3f}")
            else:
                print(f"{item['label']} | occurrences={item['occurrences']} | files={item['file_count']} | best_confidence={item['best_confidence']:.3f}")
                for file_path in item["file_paths"]:
                    print(f"  - {portable_path(file_path)}")
    return 0


def handle_find_person(args: argparse.Namespace) -> int:
    results = search_person_query(args.reference)
    print_results(results, json_mode=args.json)
    return 0


def handle_timeline(args: argparse.Namespace) -> int:
    results = timeline_search(normalize_path(args.video), args.source_type, args.merge_gap, args.show_gaps)
    print_results(results, json_mode=args.json, explain=args.explain)
    return 0


def handle_entities(args: argparse.Namespace) -> int:
    if not args.query and not args.all:
        raise SystemExit("Provide an entity query or use --all")
    results = search_entities(args.query if not args.all else "", args.entity_type)
    if not args.group_by:
        print_results(results, json_mode=args.json)
        return 0
    groups: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for item in results:
        key = str(item["file"]) if args.group_by == "file" else str(item["entity_type"])
        groups[key].append(item)
    grouped = [
        {"group": key, "count": len(items), "entities": items}
        for key, items in sorted(groups.items(), key=lambda entry: entry[0].lower())
    ]
    if args.json:
        print(simple_json_dump({"group_by": args.group_by, "groups": grouped}))
    else:
        for group in grouped:
            group_name = portable_path(group["group"]) if args.group_by == "file" else group["group"]
            print(f"\n{args.group_by}: {group_name} ({group['count']})")
            print_results(group["entities"])
    return 0


def handle_events(args: argparse.Namespace) -> int:
    print_results(event_search(args.text, args.object_label, args.within, args.before, args.after), json_mode=args.json)
    return 0


def handle_temporal(args: argparse.Namespace) -> int:
    results = temporal_search(
        args.first, args.second, args.first_source, args.second_source,
        args.relation, args.within, args.occurrence, args.limit,
    )
    print_results(results, json_mode=args.json)
    return 0


def handle_spatial(args: argparse.Namespace) -> int:
    results = spatial_search(args.first, args.second, args.relation, args.distance, args.time_window, args.limit)
    print_results(results, json_mode=args.json)
    return 0


def handle_meeting(args: argparse.Namespace) -> int:
    results = meeting_intelligence(args.file)
    if args.kind:
        results = [item for item in results if item["kind"] == args.kind]
    print_results(results, json_mode=args.json)
    return 0


def handle_chapters(args: argparse.Namespace) -> int:
    results = video_outline(args.file, args.highlights)
    print_results(results, json_mode=args.json)
    return 0


def handle_privacy(args: argparse.Namespace) -> int:
    print_results(privacy_scan(args.file_path, args.show_values), json_mode=args.json)
    return 0


def handle_compare(args: argparse.Namespace) -> int:
    result = compare_versions(args.before, args.after)
    if args.json:
        print(simple_json_dump(result))
    else:
        print(f"same_file_hash={result['same_file_hash']} | text_similarity={result['text_similarity']}")
        print(f"added_entities={len(result['added_entities'])} | removed_entities={len(result['removed_entities'])}")
        if result["added_terms"]:
            print("Added terms: " + ", ".join(result["added_terms"][:20]))
        if result["removed_terms"]:
            print("Removed terms: " + ", ".join(result["removed_terms"][:20]))
    return 0


def handle_graph(args: argparse.Namespace) -> int:
    result = knowledge_graph(args.entity, args.file_path)
    if args.json:
        print(simple_json_dump(result))
    else:
        print(f"nodes={result['node_count']} | edges={result['edge_count']}")
        for edge in result["edges"][:50]:
            print(f"{edge['from']} --{edge['relation']}--> {edge['to']} | {edge['source_type']} | {edge['timestamp']}")
    return 0


def handle_multihop(args: argparse.Namespace) -> int:
    print_results(multi_hop_retrieve(args.query, args.limit), json_mode=args.json)
    return 0


def handle_structured(args: argparse.Namespace) -> int:
    print_results(extract_structured(args.file, args.kind), json_mode=args.json)
    return 0


def handle_feedback(args: argparse.Namespace) -> int:
    save_feedback(args.query, args.file, args.relevant, args.note)
    print("Saved relevant feedback." if args.relevant else "Saved not-relevant feedback.")
    return 0


def handle_example(args: argparse.Namespace) -> int:
    print_results(query_by_example(args.reference, args.text, args.media_type, args.limit), json_mode=args.json)
    return 0


def handle_collection(args: argparse.Namespace) -> int:
    if args.collection_action == "add":
        add_to_collection(args.name, args.file, args.note)
        print("Added file to collection.")
    elif args.collection_action == "remove":
        remove_from_collection(args.name, args.file)
        print("Removed file from collection.")
    else:
        results = list_collections(args.name)
        if args.json:
            print(simple_json_dump(results))
        else:
            for item in results:
                print(f"{item['collection']} | {portable_path(item['file'])} | {item['note']}")
    return 0


def handle_caption(args: argparse.Namespace) -> int:
    caption = caption_image(args.image)
    result = {"file": normalize_path(args.image), "caption": caption, "model": "blip-image-captioning-base"}
    if args.json:
        print(simple_json_dump(result))
    else:
        print(caption or "Caption model is not available locally.")
    return 0


def handle_vqa(args: argparse.Namespace) -> int:
    answer = answer_visual_question(args.image, args.question)
    result = {"file": normalize_path(args.image), "question": args.question, "answer": answer, "model": "blip-vqa-base"}
    if args.json:
        print(simple_json_dump(result))
    else:
        print(answer)
    return 0


def handle_audio_events(args: argparse.Namespace) -> int:
    print_results(detect_audio_events(args.audio, args.top_k), json_mode=args.json)
    return 0


def handle_sound_search(args: argparse.Namespace) -> int:
    results = search_sound_text(args.text, args.limit) if args.text else search_similar_sound(args.audio, args.limit)
    print_results(results, json_mode=args.json)
    return 0


def handle_visual_regions(args: argparse.Namespace) -> int:
    print_results(search_visual_regions(args.labels, args.file_path, args.threshold, args.limit), json_mode=args.json)
    return 0


def handle_table_layout(args: argparse.Namespace) -> int:
    print_results(extract_table_layout(args.image, args.threshold, args.structure_threshold), json_mode=args.json)
    return 0


def handle_form_ai(args: argparse.Namespace) -> int:
    result = extract_form_fields(args.image)
    if args.json:
        print(simple_json_dump(result))
    else:
        print(simple_json_dump(result["fields"]))
    return 0


def handle_diarize(args: argparse.Namespace) -> int:
    print_results(diarize_media(args.file, args.speakers, args.threshold, args.window), json_mode=args.json)
    return 0


def handle_active_speakers(args: argparse.Namespace) -> int:
    print_results(active_speaker_links(args.file, args.tolerance), json_mode=args.json)
    return 0


def handle_voices(args: argparse.Namespace) -> int:
    if args.rename: rename_voice_cluster(*args.rename)
    if args.merge: merge_voice_clusters(*args.merge)
    results = cluster_voices(args.threshold) if args.recluster else list_voice_clusters()
    if args.json:
        print(simple_json_dump(results))
    elif not results:
        print("No diarized voice identities found.")
    else:
        for item in results:
            print(f"{item['voice_id']} | turns={item['turns']} | files={item['file_count']}")
            for path in item["file_paths"]: print(f"  - {portable_path(path)}")
    return 0


def handle_acl(args: argparse.Namespace) -> int:
    if args.acl_action == "grant": grant_access(args.file, args.subject_type, args.subject); print("Access granted.")
    elif args.acl_action == "revoke": revoke_access(args.file, args.subject_type, args.subject); print("Access revoked.")
    elif args.acl_action == "role-add": assign_role(args.user, args.role); print("Role assigned.")
    elif args.acl_action == "role-remove": remove_role(args.user, args.role); print("Role removed.")
    else:
        result = list_access(args.file)
        print(simple_json_dump(result))
    return 0


def handle_handwriting(args: argparse.Namespace) -> int:
    text = recognize_handwriting(args.image)
    result = {"file": normalize_path(args.image), "text": text, "model": "trocr-base-handwritten"}
    if args.json:
        print(simple_json_dump(result))
    else:
        print(text)
    return 0


def handle_contradiction(args: argparse.Namespace) -> int:
    result = compare_claims(args.premise, args.hypothesis)
    if args.json:
        print(simple_json_dump(result))
    else:
        print(f"{result['label']} | confidence={result['confidence']}")
    return 0


def handle_contradictions(args: argparse.Namespace) -> int:
    print_results(search_contradictions(args.query, args.candidates, args.limit), json_mode=args.json)
    return 0


def handle_duplicates(args: argparse.Namespace) -> int:
    print_results(find_near_duplicates(args.file, args.distance), json_mode=args.json)
    return 0


def handle_files(args: argparse.Namespace) -> int:
    results = metadata_search(args.name, args.media_type, args.extension, args.directory, args.modified_after, args.modified_before, args.min_size, args.max_size, args.min_duration, args.max_duration, args.min_width, args.created_after, args.created_before)
    print_results(results, json_mode=args.json)
    return 0


def handle_faces(args: argparse.Namespace) -> int:
    if args.rename: rename_face_cluster(*args.rename)
    if args.merge: merge_face_clusters(*args.merge)
    if args.recluster:
        cluster_faces() if args.threshold is None else cluster_faces(args.threshold)
    results = list_face_clusters(args.group_by)
    if args.json:
        print(simple_json_dump(results))
    elif not results:
        print("No face detections found in the index.")
    elif args.group_by == "file":
        for item in results:
            print(f"{portable_path(item['file'])} | face_occurrences={item['face_occurrences']} | faces={item['faces']} | labels={', '.join(item['face_labels'])}")
    else:
        for item in results:
            print(f"{item['cluster_id']} | occurrences={item['occurrences']} | files={item['file_count']}")
            for file_path in item["file_paths"]:
                print(f"  - {portable_path(file_path)}")
    return 0


def handle_status(args: argparse.Namespace) -> int:
    conn = init_db()
    rows = conn.execute("SELECT file_path, indexing_status, indexing_error FROM media_files ORDER BY file_path LIMIT 20").fetchall()
    conn.close()
    for row in rows:
        print(portable_path(row["file_path"]), row["indexing_status"], row["indexing_error"] or "")
    return 0


def handle_models(args: argparse.Namespace) -> int:
    results = offline_model_status()
    if args.json:
        print(simple_json_dump(results))
    else:
        for item in results:
            state = "ready" if item["ready"] else "INCOMPLETE"
            partial = f" | partial={item['partial_mb']} MB" if item["partial_mb"] else ""
            print(f"{item['name']} | {state} | weights={item['weights_mb']} MB{partial} | {portable_path(item['path'])}")
    return 0


def _run_command(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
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
    if args.command == "objects":
        return handle_objects(args)
    if args.command == "find-person":
        return handle_find_person(args)
    if args.command == "timeline":
        return handle_timeline(args)
    if args.command == "entities":
        return handle_entities(args)
    if args.command == "events":
        return handle_events(args)
    if args.command == "temporal":
        return handle_temporal(args)
    if args.command == "spatial":
        return handle_spatial(args)
    if args.command == "meeting":
        return handle_meeting(args)
    if args.command == "chapters":
        return handle_chapters(args)
    if args.command == "privacy":
        return handle_privacy(args)
    if args.command == "compare":
        return handle_compare(args)
    if args.command == "graph":
        return handle_graph(args)
    if args.command == "multihop":
        return handle_multihop(args)
    if args.command == "structured":
        return handle_structured(args)
    if args.command == "feedback":
        return handle_feedback(args)
    if args.command == "example":
        return handle_example(args)
    if args.command == "collection":
        return handle_collection(args)
    if args.command == "caption":
        return handle_caption(args)
    if args.command == "vqa":
        return handle_vqa(args)
    if args.command == "audio-events":
        return handle_audio_events(args)
    if args.command == "sound-search":
        return handle_sound_search(args)
    if args.command == "visual-regions":
        return handle_visual_regions(args)
    if args.command == "table-layout":
        return handle_table_layout(args)
    if args.command == "form-ai":
        return handle_form_ai(args)
    if args.command == "diarize":
        return handle_diarize(args)
    if args.command == "active-speakers":
        return handle_active_speakers(args)
    if args.command == "voices":
        return handle_voices(args)
    if args.command == "acl":
        return handle_acl(args)
    if args.command == "handwriting":
        return handle_handwriting(args)
    if args.command == "contradict":
        return handle_contradiction(args)
    if args.command == "contradictions":
        return handle_contradictions(args)
    if args.command == "duplicates":
        return handle_duplicates(args)
    if args.command == "files":
        return handle_files(args)
    if args.command == "faces":
        return handle_faces(args)
    if args.command == "status":
        return handle_status(args)
    if args.command == "models":
        return handle_models(args)
    parser.print_help()
    return 1


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    output = getattr(args, "output", None)
    if not output:
        return _run_command(args, parser)
    if args.command != "index" and not getattr(args, "json", False):
        parser.error("--output requires --json (except for the index command, which already emits JSON)")
    output_path = Path(output).expanduser()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="\n") as handle:
        with redirect_stdout(handle):
            return _run_command(args, parser)


if __name__ == "__main__":
    raise SystemExit(main())
