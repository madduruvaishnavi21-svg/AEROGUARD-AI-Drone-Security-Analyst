# AEROGUARD AI – Intelligent Drone Security Analyst

> **Implementation Status (Phases 1–5 Complete):** Core foundation, deterministic patrol simulation, OpenCV video/frame processing, Ultralytics YOLO object detection, and the offline security reasoning & historical SQLite Q&A layer are implemented and verified (`66 passed`). Live Gemini VLM integration (requires `GEMINI_API_KEY`), FastAPI, and LangChain remain deferred future work.

Modular Python foundation for an intelligent drone security analyst agent built around **FlytBase** patrol workflows. See [docs/architecture.md](docs/architecture.md) and [docs/FINAL_REPORT.md](docs/FINAL_REPORT.md) for full architecture and evaluation details.

## Architecture Overview

- **Clean `src/` Layout:** All core packages live under `src/flytbase_security/`.
- **Strict Pydantic Schemas:** Telemetry, frames, object detections, visual reasoning outputs, and security events are validated with Pydantic v2.
- **Separated AI Interfaces:**
  - **Object Detection (`ObjectDetector`):** Dedicated interface intended for a frame-level detector (e.g., YOLO) producing bounding boxes, labels, and confidence scores.
  - **Contextual Visual Reasoning (`VisualReasoner`):** Dedicated interface intended for VLM-based scene understanding (Gemini via `google-genai` in Phase 2+). VLMs are not relied upon for persistent cross-frame object tracking.
- **Deterministic Rule-Based Scoring:** Initial risk scoring uses transparent, explainable rules with supporting historical event IDs rather than opaque LLM scoring.
- **SQLite + FTS5 Storage:** Persists telemetry, frames, detections, and security events locally with SQLite `FTS5` full-text search for historical record retrieval. Vector embeddings remain an optional future enhancement.
- **Offline-First Testability:** AI interfaces are injectable and mockable so the entire ingestion, scoring, and storage pipeline runs and tests offline.

## Phase 1 Scope

Phase 1 delivers:
- Project scaffolding, configuration (`config/settings.yaml`, `.env.example`), and `src/flytbase_security/` package layout
- Pydantic models for telemetry, frames, detections, visual reasoning, and security events
- SQLite schema with `FTS5` virtual table and repository
- Image & telemetry loader (`FrameLoader`)
- Offline-mockable AI interfaces and deterministic rule-based security scorer
- Unit tests (`tests/unit/`)

> **Note:** Gemini API integration (`google-genai`), model verification, YOLO integration, and optional API/orchestration layers (FastAPI / LangChain) are intentionally deferred to later phases.

## Phase 2 Scope – Drone Simulation and Telemetry

Phase 2 adds a deterministic, offline drone patrol simulator (`src/flytbase_security/simulation/`) for the fixed fictional property **AeroGuard Logistics & Research Campus**:

- **Fixed Security Zones:** `main_gate`, `parking_area`, `warehouse`, and `restricted_perimeter` (flagged restricted in `config/settings.yaml`)
- **Reproducible Scenarios:**
  - `normal_patrol`
  - `vehicle_arriving_main_gate`
  - `person_entering_restricted_area`
  - `person_loitering_main_gate`
  - `night_suspicious_activity`
- **Synthetic Frames & Structured Dataset:** Generates clearly labelled synthetic JPEG surveillance frames (`SYNTHETIC SIMULATED DRONE FRAME - NOT REAL CAMERA FOOTAGE`) paired with validated `DroneTelemetry` JSON (`frames/`, `telemetry/`, `manifest.json`) ready for `FrameLoader` and `SecurityPipeline`.

## Setup & Running Tests (Windows PowerShell)

```powershell
# 1. Create virtual environment with Python 3.12
& "C:\Users\vaish\AppData\Local\Python\pythoncore-3.12-64\python.exe" -m venv .venv

# 2. Install Phase 1 & 2 package and dev dependencies
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"

# 3. Run full test suite (Phase 1 + Phase 2)
.\.venv\Scripts\python.exe -m pytest -v
```

## Generating and Inspecting a Sample Patrol (Windows PowerShell)

```powershell
# List fixed property zones and available scenarios
.\.venv\Scripts\python.exe -m flytbase_security.simulation --list-scenarios

# Generate a reproducible patrol dataset and print sample telemetry
.\.venv\Scripts\python.exe -m flytbase_security.simulation --scenario night_suspicious_activity --seed 42 --frames 6 --interval 10 --inspect

# Inspect the generated manifest and dataset files
Get-Content .\data\simulated_patrols\night_suspicious_activity_seed42\manifest.json
Get-ChildItem .\data\simulated_patrols\night_suspicious_activity_seed42\frames
Get-ChildItem .\data\simulated_patrols\night_suspicious_activity_seed42\telemetry
```

## Phase 3 Scope – Video and Frame Processing

Phase 3 (`src/flytbase_security/processing/`) prepares video and image frames with synchronized telemetry for downstream AI analysis:

- **Video Ingestion (`VideoIngestor`):** Uses OpenCV (`opencv-python-headless`) to read `.mp4`/`.avi`/`.mov`/`.mkv` video streams, sample frames at configurable intervals, and compute UTC frame timestamps.
- **Non-Destructive Image Preprocessing (`ImageProcessor`):** Validates integrity/dimensions via `FrameLoader` and resizes images in memory while preserving original source files, `frame_id`s, and `is_synthetic` metadata.
- **Telemetry Synchronization (`TelemetrySynchronizer`):** Matches frame timestamps to the nearest `DroneTelemetry` within `max_sync_tolerance_seconds` and explicitly reports unmatched frames instead of inventing telemetry.
- **Duplicate-Safe Indexing (`FrameIndexer` & `MediaProcessingPipeline`):** Indexes processed frames into SQLite without creating duplicate rows on repeated runs and verifies increasing cumulative dwell time on loitering scenarios.

```powershell
# Process a generated Phase 2 patrol dataset into SQLite
.\.venv\Scripts\python.exe -m flytbase_security.processing --dataset .\data\simulated_patrols\person_loitering_main_gate_seed42
```

## Phase 4 Scope – YOLO Object Detection

Phase 4 integrates Ultralytics YOLO (`src/flytbase_security/ai/yolo_detector.py` and `src/flytbase_security/pipeline/detection_pipeline.py`) independently from Gemini visual reasoning:

- **Pretrained Model & Licensing:** Configured by default to use `yolo26n.pt` via the `ultralytics` package (`>=8.3.0`, verified on `8.4.225`). Ultralytics YOLO code and pretrained COCO weights are licensed under **AGPL-3.0** (free for open-source/research; an Ultralytics Enterprise License is required for closed commercial deployment).
- **Model Lifecycle & Device Support:** Weights are loaded once per `YOLOObjectDetector` instance and reused across frames. Supports CPU inference and automatic GPU selection (`device: "auto"`).
- **Supported Classes:** `person`, `car`, `truck`, `bus`, `motorcycle`, and `bicycle` (mapped into `DetectedObject` and `DetectionResult` with normalized `[0, 1]` bounding boxes, confidence, `frame_id`, and UTC `detected_at` timestamp).
- **Pipeline & Persistence:** `DetectionPipeline` persists detections (including empty runs via `detection_runs`), skips duplicate inference unless `--force` / `force=True` is set, and optionally saves bounding-box annotated JPEG copies without modifying source images.

### Configuration (`config/settings.yaml`)

```yaml
yolo:
  model_path: "models/yolo26n.pt"
  confidence_threshold: 0.25
  iou_threshold: 0.45
  device: "auto"
  imgsz: 640
  auto_download: false
  supported_classes: ["person", "car", "truck", "bus", "motorcycle", "bicycle"]
```

Downloaded `.pt` weights (`models/*.pt`) and annotation outputs (`data/annotations/`) are gitignored.

### Run YOLO Detection on Real Sample Images (Windows PowerShell)

```powershell
# Download yolo26n.pt if missing locally and evaluate on bundled real sample images
.\.venv\Scripts\python.exe -m flytbase_security.ai.yolo_cli --images .\.venv\Lib\site-packages\ultralytics\assets\bus.jpg .\.venv\Lib\site-packages\ultralytics\assets\zidane.jpg --download-weights --annotate-dir .\data\annotations\phase4_eval --db-path .\data\db\phase4_eval.db
```

**Observed Sample Output (`yolo:yolo26n.pt` on CPU):**
- `bus.jpg`: `5` detections (`bus 0.8806`, `person 0.8720`, `person 0.8608`, `person 0.8462`, `person 0.6562`), `6250.15 ms` (includes cold first-frame model warmup)
- `zidane.jpg`: `2` detections (`person 0.8949`, `person 0.8533`), `155.67 ms` (warm)
- `frm_night_suspicious_activity_s42_0001.jpg` (synthetic 2D schematic): `0` detections, `110.55 ms`

### Run All Tests

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

Latest verified result: **66 passed** (offline test suite; no live Gemini/API calls).

## Phase 5 Scope – Offline Security Reasoning & Historical Analyst

Phase 5 adds an offline-capable security reasoning layer (`src/flytbase_security/ai/offline_reasoner.py` and `src/flytbase_security/reasoning/`) that works without any external API keys:

- **`OfflineSecurityReasoner` (`VisualReasoner` implementation):** Synthesizes structured scene summaries, observed activities, risk cues, and explicit `missing_context` flags from `DetectionResult`, `DroneTelemetry`, zone sensitivity, UTC after-hours rules, and recent SQLite events.
- **Explainable Risk & Recommendations (`SecurityAnalystService`):** Produces `IncidentReport`s with rule-level score breakdowns (`ScoringReason`), correlated `supporting_event_ids`, and priority-tagged `IncidentRecommendation`s (`routine`, `monitor`, `dispatch`, `escalate`).
- **Historical Context Retrieval (`answer_query`):** Queries stored SQLite events via sanitized `FTS5` search plus structured filters (`zone_id`, `severity`, time range), reporting missing history rather than inventing incidents.

### Run Offline Security Reasoning & Historical Q&A (Windows PowerShell)

```powershell
# Analyze a Phase 2 simulated patrol dataset offline into SQLite
.\.venv\Scripts\python.exe -m flytbase_security.reasoning analyze-dataset --dataset .\data\simulated_patrols\night_suspicious_activity_seed42 --db-path .\data\db\phase5_demo.db

# Query stored historical security events using SQLite FTS5
.\.venv\Scripts\python.exe -m flytbase_security.reasoning ask --query "restricted perimeter after-hours" --db-path .\data\db\phase5_demo.db
```

### Current Limitations

- **Synthetic schematics vs real photography:** Phase 2 synthetic frames are 2D geometric schematics intended for pipeline/mock tests and yield `0` detections under COCO-pretrained `yolo26n.pt`.
- **No precision/recall benchmark yet:** Sample detections confirm inference integration only; accuracy, precision, and recall are not claimed without a labelled aerial/drone evaluation dataset.
- **Frame-level detection & offline rule reasoning only:** YOLO detects object categories per frame, and `OfflineSecurityReasoner` uses deterministic telemetry/detection rules. Live Gemini VLM visual understanding (`google-genai`), cross-frame object tracking, live drone telemetry streaming, FastAPI, and LangChain are not implemented.
- **CPU warmup latency:** First-frame CPU inference includes PyTorch/model initialization overhead (`~6.25 s` observed vs `~110–156 ms` warm).
- **CLI scope:** `yolo_cli` runs on image paths, while `DetectionPipeline` also accepts `ProcessedFrame` batches from Phase 3 via Python API.
