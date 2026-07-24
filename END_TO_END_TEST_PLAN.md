# Universal Media Search: End-to-End Test Plan

This plan covers every command exposed by `ums.py`, including successful,
filtered, empty-result, persistence, JSON-export, duplicate, ACL, and offline
runtime cases.

## 1. Command and path conventions

Run commands from the project root. In the examples, replace `<TEST_ROOT>` with
the absolute path to the fixture directory and `<OUT>` with a writable output
directory.

Use the virtual-environment interpreter directly if activation is unavailable:

- Windows: `.\.venv\Scripts\python.exe ums.py ...`
- Linux/macOS: `./.venv/bin/python ums.py ...`

The shorter `python ums.py ...` form below means either of these. Commands use
UMS's `--output` option instead of shell redirection so JSON export is
OS-independent.

## 2. Required input fixtures

Create this small, controlled test collection before indexing:

| File | Required content |
| --- | --- |
| `docs/welcome_en.txt` | `Welcome to the quarterly payment meeting. Alice works for Acme Corporation in Hyderabad.` |
| `docs/welcome_romanized.txt` | `Swagatham. Mee peru enti? Chellimpu repu chestamu.` |
| `docs/entities.txt` | A URL, IPv4 address, phone number, email, date, currency amount, account-like ID, document ID, and vehicle registration. Example: `https://acme.example`, `192.168.10.25`, `alice@example.com`, `2026-07-21`, `INR 12500`, `ACCT-998877`, `DOC-2026-42`, `TS09AB1234`. |
| `docs/version_1.txt` | `The launch is Monday. Budget is INR 10000.` |
| `docs/version_2.txt` | `The launch is Tuesday. Budget is INR 12000.` |
| `docs/private.txt` | `Confidential merger payment reference PRIVATE-42.` |
| `images/invoice.png` | Printed invoice containing `Invoice 42`, a two-column item/amount table, `Total INR 12500`, and `alice@example.com`. |
| `images/handwritten.png` | Clearly handwritten English text such as `Call Alice on Monday`. |
| `images/scene.jpg` | A person beside a car, with a visible company logo or other distinctive symbol. |
| `images/scene_crop.jpg` | A cropped/resized copy of `scene.jpg`. |
| `images/receipt.png` | A receipt containing merchant, date, line items, and total fields. |
| `audio/meeting.wav` | Two or three alternating speakers; include `We decided to approve the payment`, `Alice will send the invoice by Friday`, a question, silence, and applause. |
| `audio/applause_query.wav` | A short excerpt containing the same or similar applause. |
| `video/meeting.mp4` | The meeting audio plus repeated faces, visible invoice text, a car, a person, a logo, and at least two clear scene cuts. |
| `video/meeting_trimmed.mp4` | A trimmed/re-encoded excerpt of `meeting.mp4`. |
| `video/meeting_copy.mp4` | Byte-for-byte copy of `meeting.mp4`. |
| `video/query.mp4` | Short query clip taken from or semantically related to `meeting.mp4`. |

Exact ML scores and cluster numbers are machine/data dependent. Assertions
should check documented fields, ordering, thresholds, and known fixture
presence rather than hard-code a particular floating-point score or ID.

## 3. Preflight and model tests

| Test | Command | Expected result |
| --- | --- | --- |
| CLI availability | `python ums.py --help` | Exit code 0; every command tested below is listed. |
| Model inventory | `python ums.py models --json --output <OUT>/models.json` | Valid UTF-8 JSON array. Required models report `ready: true`. `donut-form` may report `ready: false` and `partial_mb: 511.8` until its interrupted download completes. |
| Index status before test | `python ums.py status` | Existing file paths and statuses print without a traceback; an empty database is also valid. |
| Offline guard | Disconnect networking, then run `python ums.py models` and one search after indexing. | Commands do not attempt an internet download. Runtime uses only local models. |

Offline MFCC diarization is the supported test path. Pyannote and an HF token
are not required.

## 4. Indexing, duplicate prevention, and estimates

| Test | Command/input | Expected result |
| --- | --- | --- |
| Work estimate | `python ums.py index <TEST_ROOT> --estimate` | JSON contains `supported_files`, per-type counts, time range, first-load range, and generated storage in MB; no media records are added. |
| Initial indexing | `python ums.py index <TEST_ROOT>` | Every supported unique file prints `INDEXING` then `INDEXED`; summary counts are correct; unsupported files are ignored. |
| Current-file visibility | Observe initial-index output. | Each file path is printed before expensive processing begins. |
| Unchanged rerun | Run `python ums.py index <TEST_ROOT>` again. | Unchanged files print `SKIPPED unchanged` and are not reprocessed. |
| Global exact duplicate | Add the byte-identical `meeting_copy.mp4` in another directory, then index again. | It is marked `duplicate` and references the original path without repeating extraction. |
| Force rebuild | `python ums.py index <TEST_ROOT> --force` | Derived rows for each path are replaced, not appended indefinitely; files are processed again. |
| Error isolation | Add a deliberately corrupt supported file and index. | That file is marked `error`; subsequent files continue indexing. `ums.py status` shows its error text. |

Run one force rebuild after installing CLAP or correcting OpenCLIP so existing
audio/video rows receive CLAP embeddings and legacy 128-dimensional image hash
vectors are replaced by real 512-dimensional OpenCLIP vectors.

## 5. Text, multilingual, semantic, and unified search

| Test | Command | Input and expected result |
| --- | --- | --- |
| Keyword | `python ums.py search "payment" --mode keyword --json` | `welcome_en.txt`, transcript, or OCR evidence containing the literal term; each result has file, source, text, and score fields. |
| Vector/semantic | `python ums.py search "a person greeting attendees" --mode vector --json` | Informal wording can retrieve semantically related welcome/meeting evidence without exact words; no vector dimension exception. |
| Hybrid | `python ums.py search "approve the invoice" --mode hybrid --explain --json` | Combined keyword/vector ranking with `keyword_score`, `vector_score`, and explanation evidence where applicable. |
| Romanized meaning | `python ums.py search "swagatham" --mode keyword --explain --json` | Finds English `welcome` and/or native/romanized equivalents through local query expansion. |
| Romanized phrase | `python ums.py search "mee peru enti" --mode hybrid --json` | Retrieves evidence equivalent to `what is your name` when glossary/transliteration coverage exists. |
| Non-English indexed text | Search for the English meaning of native-script or romanized fixture text. | Locally translated English evidence is searchable after indexing. |
| Exclusion | `python ums.py search "payment" --exclude car --exclude PRIVATE-42 --json` | No returned searchable text/object field contains an excluded term. |
| Source filter | `python ums.py search "payment" --source transcript --json` | Every result has transcript source. Repeat with `ocr`, `frame_summary`, `scene_summary`, and `audio_event`. |
| Time filter | `python ums.py search "payment" --from 10 --to 60 --json` | Timestamped hits overlap the requested interval. |
| Language filter | `python ums.py search "welcome" --language en --json` | Only English-detected evidence remains. |
| Directory/type filter | `python ums.py search "payment" --directory <TEST_ROOT>/video --type video --json` | Every result belongs to a video under that directory. |
| Size/duration/date filters | `python ums.py search "payment" --min-size 1000 --min-duration 10 --modified-after 0 --json` | All results satisfy joined media metadata constraints. |
| OCR confidence | `python ums.py search "invoice" --min-ocr-confidence 70 --json` | Low-confidence OCR frames are removed independently; qualifying evidence remains. |
| Quality flag | `python ums.py search "meeting" --quality-flag no_readable_text --json` | Only files carrying the requested quality flag remain; an empty array is valid if fixtures have readable text. |
| Natural-language filters | `python ums.py search "payment in videos longer than 10 seconds" --natural-filters --json` | Parsed video/duration restrictions are applied while `payment` remains the content query. |
| Score/limit | `python ums.py search "meeting" --min-score 0.5 --limit 3 --json` | At most three results, sorted descending, each score at least 0.5. |
| Auto input detection | `python ums.py search <TEST_ROOT>/images/scene.jpg --json` | The path is detected as an image without specifying `--input-kind`. |
| Explicit input type | `python ums.py search <TEST_ROOT>/audio/meeting.wav --input-kind audio --json` | Audio query is accepted and produces media-derived matches. |
| Empty result | Search a unique nonsense string in keyword mode. | Valid empty JSON array/no-results output, not an exception. |

## 6. Query-by-media and similarity

| Test | Command | Expected result |
| --- | --- | --- |
| Image query | `python ums.py search-image <TEST_ROOT>/images/scene_crop.jpg --json` | `scene.jpg` and/or frames from `meeting.mp4` rank highly by visual similarity. |
| Audio query | `python ums.py search-audio <TEST_ROOT>/audio/applause_query.wav --json` | Transcript-derived or audio-derived matching evidence is returned. |
| Video query | `python ums.py search-video <TEST_ROOT>/video/query.mp4 --json` | Related video/transcript/frame evidence is returned. |
| Similar file | `python ums.py similar <TEST_ROOT>/video/meeting_trimmed.mp4 --json` | Original meeting video is among top similar candidates. |
| Example plus text | `python ums.py example <TEST_ROOT>/images/scene_crop.jpg "person near a car" --type video --limit 10 --json` | Results satisfy media similarity plus the text condition and are limited to videos. |

## 7. OCR, captions, VQA, handwriting, objects, regions, and faces

| Test | Command | Expected result |
| --- | --- | --- |
| Caption | `python ums.py caption <TEST_ROOT>/images/scene.jpg --json` | JSON has `caption` and local BLIP model name; caption describes visible content. |
| VQA | `python ums.py vqa <TEST_ROOT>/images/scene.jpg "What vehicle is visible?" --json` | Non-empty local BLIP answer, normally `car` or equivalent. |
| Handwriting | `python ums.py handwriting <TEST_ROOT>/images/handwritten.png --json` | Recognized text approximates `Call Alice on Monday`; minor OCR errors are acceptable. |
| Find object | `python ums.py find-object car --json` | Car detections include confidence, file, bbox, and video timestamp where applicable. |
| Object inventory | `python ums.py objects --group-by object --json` | Objects grouped by label with occurrences, file counts, and file paths. |
| Objects by file | `python ums.py objects --group-by file --json` | Each group contains a file and its detected labels/counts. |
| Semantic visual region | `python ums.py visual-regions person "company logo" --file <TEST_ROOT>/video/meeting.mp4 --threshold 0.05 --json` | OWL-ViT returns matching boxes, labels, frame paths, scores, and timestamps. |
| Face clustering | `python ums.py faces --recluster --json` | Repeated appearances are grouped into `face_###` clusters and include embedding IDs/file paths. |
| Faces by file | `python ums.py faces --group-by file --json` | Per-file occurrence and distinct-face counts. |
| Face naming | `python ums.py faces --rename face_001 Alice --json` | Subsequent face listing uses `Alice`. Use the actual discovered cluster ID. |
| Face merge | `python ums.py faces --merge Alice face_002 --json` | Source cluster occurrences move to target; use two real clusters. |
| Person query | `python ums.py find-person <TEST_ROOT>/images/scene.jpg --json` | Similar saved face embeddings are ranked; repeated person frames should match. |

## 8. Audio events, sound similarity, diarization, and voice identity

| Test | Command | Expected result |
| --- | --- | --- |
| Audio events | `python ums.py audio-events <TEST_ROOT>/audio/meeting.wav --top-k 5 --json` | Five or fewer AST labels with scores; applause/speech-like labels should be plausible. |
| Sound by text | `python ums.py sound-search --text "applause and cheering" --limit 10 --json` | Force-reindexed meeting media ranks by CLAP audio/text similarity. |
| Sound by example | `python ums.py sound-search --audio <TEST_ROOT>/audio/applause_query.wav --json` | Similar audio/video soundtracks rank above unrelated sounds. |
| Known-count diarization | `python ums.py diarize <TEST_ROOT>/audio/meeting.wav --speakers 3 --json` | Timestamped `speaker_01`… turns persisted in SQLite; three local labels are used when enough turns exist. |
| Inferred diarization | `python ums.py diarize <TEST_ROOT>/video/meeting.mp4 --threshold 0.82 --window 3 --json` | Speaker turns are inferred offline; no pyannote download or network request. |
| Voice inventory | `python ums.py voices --recluster --threshold 0.85 --json` | Cross-file `voice_###` clusters contain turn/file counts and file paths. |
| Voice naming | `python ums.py voices --rename voice_001 Alice --json` | Listing shows `Alice`; use a discovered ID. |
| Voice merge | `python ums.py voices --merge Alice voice_002 --json` | Source identity is merged into target. |
| Speaker/face evidence | `python ums.py active-speakers <TEST_ROOT>/video/meeting.mp4 --tolerance 2.5 --json` | Links include speaker, voice identity, visible face cluster, timestamps, score, and the disclaimer that evidence is co-occurrence rather than verified lip sync. |

## 9. Timeline, temporal, spatial, and cross-modal events

| Test | Command | Expected result |
| --- | --- | --- |
| Full timeline | `python ums.py timeline <TEST_ROOT>/video/meeting.mp4 --show-gaps --explain --json` | Chronological transcript/OCR/scene/entity/object evidence and explicit gaps. |
| Filtered/merged timeline | `python ums.py timeline <TEST_ROOT>/video/meeting.mp4 --source transcript --merge-gap 5 --json` | Only transcript events; adjacent evidence within five seconds is merged. |
| Object-near-text event | `python ums.py events "payment" --object car --within 15 --json` | Same-video text and car detections within 15 seconds are paired. |
| Directed event window | `python ums.py events "payment" --object car --before 5 --after 20 --json` | Matches respect asymmetric before/after bounds. |
| Temporal before | `python ums.py temporal "approve" "invoice" --first-source transcript --second-source transcript --relation before --within 60 --json` | Pairs have first timestamp before second and gap at most 60 seconds. |
| First/last occurrence | Repeat temporal test with `--occurrence first`, then `last`. | Only the requested occurrence is paired. |
| Spatial relation | `python ums.py spatial person car --relation left_of --time-window 0.1 --json` | Boxes come from the same/near-identical frame timestamp and satisfy left-of geometry. |
| Spatial proximity | `python ums.py spatial person car --relation near --distance 200 --json` | Returned bbox edge distance is within 200 pixels. |

## 10. Entities, privacy, structured data, graph, and multi-hop retrieval

| Test | Command | Expected result |
| --- | --- | --- |
| Entity lookup | `python ums.py entities "ACCT-998877" --json` | Matching account-like entity and its source file/chunk. |
| All entities | `python ums.py entities --all --json` | Valid array containing URL, IP, email/phone/date/amount/document/vehicle entities present in fixtures. |
| Entity kind | `python ums.py entities --all --kind url --json` | Only URL entities. Use an actual entity-type spelling shown by the all-entities output. |
| Group entities | `python ums.py entities --all --group-by file --json` and `--group-by type` | JSON contains the requested grouping and counts. |
| Privacy redaction | `python ums.py privacy --file <TEST_ROOT>/docs/entities.txt --json` | Sensitive values are detected but redacted by default. |
| Privacy reveal | Add `--show-values`. | Complete values are shown only when explicitly requested. |
| Indexed structured extraction | `python ums.py structured <TEST_ROOT>/images/invoice.png --kind all --json` | Offline heuristic table/form records extracted from indexed OCR text. |
| Table layout model | `python ums.py table-layout <TEST_ROOT>/images/invoice.png --json` | Table bbox and row/column/header geometry from both local Table Transformer models. |
| Donut form model | `python ums.py form-ai <TEST_ROOT>/images/receipt.png --json` | When `donut-form` is ready, JSON contains structured receipt fields. While incomplete, expected result is the explicit local-model-not-available error—not a network attempt. |
| Knowledge graph | `python ums.py graph Acme --json` | File/entity nodes and relation edges connect Acme evidence to source files. |
| Graph by file | `python ums.py graph --file <TEST_ROOT>/docs/entities.txt --json` | All returned edges are derived from that file. |
| Multi-hop RAG | `python ums.py multihop "Which files connect Alice to Acme?" --limit 20 --json` | Evidence is expanded through shared indexed entities and includes source paths. |

## 11. RAG, summaries, meeting intelligence, contradictions, and versions

| Test | Command | Expected result |
| --- | --- | --- |
| Retrieve | `python ums.py retrieve "Who will send the invoice?" --json` | Ranked evidence chunks with file/source/timestamp fields. |
| Extractive answer | `python ums.py ask "Who will send the invoice?" --mode extractive --json` | Answer identifies Alice when transcript quality is adequate; JSON includes supporting evidence. |
| Local-answer mode | Repeat with `--mode local`. | Uses configured local answer path and never calls an internet service; behavior may fall back to local/extractive logic. |
| Chat | `python ums.py chat`, enter the question, then send EOF (`Ctrl+Z`, Enter on Windows; `Ctrl+D` on Unix). | Prints a local evidence-grounded answer and exits cleanly. |
| Topic/chapter outline | `python ums.py chapters <TEST_ROOT>/video/meeting.mp4 --json` | Chronological extractive chapters with timestamps and representative text. |
| Highlights | Add `--highlights`. | Highest-scoring moments are returned instead of the full outline. |
| Meeting intelligence | `python ums.py meeting <TEST_ROOT>/audio/meeting.wav --json` | Decision, action-item, and question candidates with transcript timestamps. |
| Meeting kind | Add `--kind action_item`. | Every result has action-item kind. |
| Pair contradiction | `python ums.py contradict "The launch is Monday" "The launch is Tuesday" --json` | Label is contradiction with a high local NLI confidence for this clear pair. |
| Indexed contradictions | `python ums.py contradictions "launch date" --candidates 12 --limit 10 --json` | Cross-file contradictory evidence from `version_1.txt` and `version_2.txt` is returned when retrieval includes both. |
| Version comparison | `python ums.py compare <TEST_ROOT>/docs/version_1.txt <TEST_ROOT>/docs/version_2.txt --json` | `same_file_hash` is false; added/removed terms/entities and text similarity reflect Tuesday/12000 versus Monday/10000. |

## 12. Duplicates and metadata

| Test | Command | Expected result |
| --- | --- | --- |
| Cropped image duplicate | `python ums.py duplicates <TEST_ROOT>/images/scene_crop.jpg --json` | Original image is found through region perceptual hashes within configured distance. |
| Trimmed video duplicate | `python ums.py duplicates <TEST_ROOT>/video/meeting_trimmed.mp4 --distance 8 --json` | Original video candidate includes sampled-frame matches, region pairs, trim offset, and coverage. |
| File metadata | `python ums.py files --name meeting --type video --extension .mp4 --json` | Only indexed MP4 videos with matching names. |
| Metadata dimensions/duration | `python ums.py files --min-duration 10 --min-width 640 --json` | Every result meets duration and width constraints. |
| Metadata size/date/directory | `python ums.py files --directory <TEST_ROOT>/video --min-size 1000 --modified-after 0 --created-after 0 --json` | Results satisfy every requested filesystem/media condition. |

## 13. Relevance feedback, collections, and ACLs

| Test | Command | Expected result |
| --- | --- | --- |
| Positive feedback | `python ums.py feedback "payment" <TEST_ROOT>/docs/welcome_en.txt --relevant --note "known good"` | Confirmation prints; later payment search promotes/retains that path. |
| Negative feedback | Repeat for an unrelated result with `--not-relevant`. | Confirmation prints; later search demotes/removes it according to feedback logic. |
| Collection add | `python ums.py collection add investigations <TEST_ROOT>/video/meeting.mp4 --note "primary meeting"` | Confirmation and persistent collection row. |
| Collection list | `python ums.py collection list investigations --json` | Entry contains collection, portable file path, and note. |
| Collection remove | `python ums.py collection remove investigations <TEST_ROOT>/video/meeting.mp4`, then list. | Confirmation; removed path no longer appears. |
| Assign role | `python ums.py acl role-add alice analyst` | Local role assignment saved. |
| Grant role | `python ums.py acl grant <TEST_ROOT>/docs/private.txt role analyst` | First grant changes that file from default-open to restricted. |
| Grant direct user | `python ums.py acl grant <TEST_ROOT>/docs/private.txt user bob` | Bob receives direct read access. |
| ACL inventory | `python ums.py acl list --file <TEST_ROOT>/docs/private.txt --json` | Grants plus user-role assignments are listed. |
| Authorized search | `python ums.py search "PRIVATE-42" --user alice --json` | Alice sees the restricted result through analyst role. |
| Unauthorized search | `python ums.py search "PRIVATE-42" --user charlie --json` | Restricted file is absent. |
| ACL RAG | Repeat `retrieve` and `ask` with `--user alice`, then `--user charlie`. | Authorized evidence is available only to Alice. |
| Revoke | Revoke Bob with `python ums.py acl revoke <TEST_ROOT>/docs/private.txt user bob`; remove Alice's role with `acl role-remove alice analyst`. | Subsequent searches no longer expose the file to those identities. |

ACLs are default-open: a file is unrestricted until its first grant exists.
Direct administrative analysis commands are intended for trusted local users;
`search`, `retrieve`, and `ask` are the ACL-enforced query interfaces.

## 14. JSON, Unicode, portable paths, and error behavior

| Test | Command | Expected result |
| --- | --- | --- |
| OS-independent export | `python ums.py search "welcome" --json --output <OUT>/results.json` | UTF-8 JSON file is created without shell redirection. |
| Unicode export | Search native Telugu/Tamil/Kannada/Malayalam/Gujarati text and export it. | JSON parses successfully; no Windows `cp1252` `UnicodeEncodeError`. |
| JSON validity | Open exported files with any standards-compliant JSON parser. | No progress messages or model logs appear before the opening `{` or `[`. |
| Portable returned paths | Inspect JSON returned on Windows and Linux. | Paths are serialized consistently for display/export and remain usable by UMS path normalization. |
| Missing file | Run a file-taking command with a nonexistent path. | Clear nonzero error identifying the missing input, not an unrelated traceback. |
| Missing optional model | Temporarily point an optional model environment variable to an empty directory. | Clear `not available locally` error and no runtime download. Restore the variable afterward. |
| No matches | Run object/entity/face/voice/search commands against an empty or irrelevant index. | Empty valid result or explicit `No ... found`; never invalid JSON. |

## 15. Final acceptance checklist

The test run is accepted when:

1. Every supported fixture indexes or produces an intentional, isolated error.
2. A second normal index skips unchanged and exact-duplicate content.
3. Search works for keyword, semantic, hybrid, romanized, native-language, and
   image/audio/video queries.
4. Search filters, explanations, timelines, entities, objects, faces, speakers,
   ACLs, and JSON exports match the assertions above.
5. Cropped/trimmed duplicate tests locate their originals.
6. Offline execution makes no network request.
7. `python ums.py models` reports every required model ready. Donut is optional
   until its interrupted download completes; only the `form-ai` test is blocked.
8. `python ums.py status` contains no unexpected indexing errors.

For a failure, record the exact command, input filename, complete traceback,
`python ums.py status`, and `python ums.py models --json` before changing data or
configuration.

## 16. Adding Romanized vocabulary

Edit `data/romanized_glossary.json` to add domain vocabulary and alternate
spellings. Each entry accepts `romanized`, `native`, and `english` arrays.
Re-index Romanized source files after changing the glossary so indexed
`translated_text` is enriched. Query expansion takes effect immediately for
existing English/native evidence.
