# AEROGUARD AI – Final Technical Report (Phases 1–5)

## 1. Project Overview and Objectives

**AEROGUARD AI – Intelligent Drone Security Analyst** (`aeroguard-ai`) is a modular Python system designed around FlytBase autonomous drone patrol workflows. Its objective across Phases 1–5 is to establish a reliable, tested, offline-capable system for ingesting drone surveillance imagery and video, synchronizing frames with drone telemetry, performing frame-level YOLO object detection for people and vehicles, synthesizing explainable security events and actionable recommendations offline, and querying historical records in SQLite with full-text search (`FTS5`).

---

## 2. Architecture and Implementation

The codebase follows a clean `src/`-layout package structure under `src/flytbase_security/` with strict Pydantic v2 validation and dependency injection:

- **`config.py` & `config/settings.yaml`:** Loads non-secret YAML defaults (`StorageConfig`, `IngestionConfig`, `ZonesConfig`, `ScoringConfig`, `AIConfig`, `YOLOConfig`, `SimulationDefaultsConfig`, `ProcessingConfig`) with `AEROGUARD_*` environment variable overrides via `pydantic-settings`.
- **`models/`:** Canonical Pydantic schemas (`telemetry.py`, `frame.py`, `detection.py`, `event.py`) shared across all phases without duplication.
- **`ai/interfaces.py`:** Separates `ObjectDetector` (frame-level object detection) from `VisualReasoner` (contextual scene reasoning reserved for Phase 5+ Gemini integration), allowing offline mocking across the entire test suite.
- **`storage/`:** `DatabaseManager` and `SecurityRepository` manage SQLite tables (`telemetry`, `frames`, `detections`, `detection_runs`, `security_events`) and the `security_events_fts` (`FTS5`) virtual table.

See [docs/architecture.md](architecture.md) for the Mermaid component diagram.

---

## 3. Implemented Features by Phase

### Phase 1 – Foundation, Schemas, Scoring & Storage
- Pydantic v2 domain models with UTC timestamp normalization, coordinate bounds, and bounding-box geometry checks.
- `FrameLoader` (`ingestion/loader.py`) validating file size, MIME type (`image/jpeg`, `image/png`, `image/webp`), Pillow image integrity, dimensions, and SHA-256 checksums.
- `RuleBasedSecurityScorer` (`scoring/rules.py`) computing transparent risk scores (`0–100`) and severity levels (`info` to `critical`) with explainable `ScoringReason`s and `supporting_event_ids`.
- `SecurityPipeline` (`pipeline/processor.py`) and `SecurityRepository` (`storage/repository.py`) with SQLite `FTS5` BM25 search.

### Phase 2 – Deterministic Drone Simulation & Telemetry
- Fixed fictional campus (**AeroGuard Logistics & Research Campus**) in `simulation/property_map.py` with four zones: `main_gate`, `parking_area`, `warehouse`, and `restricted_perimeter`.
- Seed-reproducible simulator (`DronePatrolSimulator`) generating unique `frame_id`s, UTC timestamps, GPS coordinates, altitude, `speed_mps`, heading, and `DroneTelemetry` JSON.
- Five reproducible scenarios: `normal_patrol`, `vehicle_arriving_main_gate`, `person_entering_restricted_area`, `person_loitering_main_gate`, and `night_suspicious_activity`.
- `SyntheticFrameRenderer` rendering clearly labelled 2D schematic JPEG frames (`SYNTHETIC SIMULATED DRONE FRAME - NOT REAL CAMERA FOOTAGE`) and structured `manifest.json` datasets.

### Phase 3 – Video & Frame Processing
- `VideoIngestor` (`processing/video_ingestor.py`) using OpenCV to read `.mp4`, `.avi`, `.mov`, and `.mkv` files with configurable time-interval or frame-stride sampling and calculated UTC timestamps.
- `ImageProcessor` (`processing/image_processor.py`) performing non-destructive resizing and JPEG normalization in memory while preserving original files, `frame_id`s, `original_image` metadata, and `is_synthetic` flags.
- `TelemetrySynchronizer` (`processing/telemetry_sync.py`) matching frames to the nearest `DroneTelemetry` within `max_tolerance_seconds` via binary search and explicitly reporting unmatched frames instead of inventing data.
- `FrameIndexer` and `MediaProcessingPipeline` (`processing/frame_indexer.py`, `processing/dataset_processor.py`) enforcing duplicate-safe SQLite indexing and strictly increasing cumulative dwell verification for `person_loitering_main_gate`.

### Phase 4 – YOLO Object Detection
- `YOLOObjectDetector` (`ai/yolo_detector.py`) implementing `ObjectDetector` for both `LoadedFrame` and `ProcessedFrame` inputs without reading simulated metadata.
- Lazy single-load weight caching, CPU inference with optional automatic CUDA selection (`device: "auto"`), configurable `confidence_threshold` and `iou_threshold`, class filtering (`person`, `car`, `truck`, `bus`, `motorcycle`, `bicycle`), and graceful error handling (`YOLOModelLoadError`, `YOLODetectionError`).
- `DetectionPipeline` (`pipeline/detection_pipeline.py`) running independently from VLM reasoning, persisting results (including zero-detection scans via `detection_runs`), skipping duplicate detections unless forced, and optionally saving bounding-box annotated JPEG copies via `annotate_frame_image()`.

### Phase 5 – Offline Security Reasoning & Historical Analyst
- `OfflineSecurityReasoner` (`ai/offline_reasoner.py`) implementing `VisualReasoner` completely offline without an API key, generating factual scene summaries, observed activities, risk cues, and explicit `missing_context` flags from detections, telemetry, zone sensitivity, UTC after-hours rules, and `recent_events`.
- `SecurityAnalystService` (`reasoning/analyst.py`) generating explainable `IncidentReport`s with `ScoringReason` breakdowns and priority-tagged `IncidentRecommendation`s (`routine`, `monitor`, `dispatch`, `escalate`).
- Grounded historical Q&A (`answer_query`) combining sanitized SQLite `FTS5` search with structured filters (`zone_id`, `severity`, time window) and explicit missing-history reporting.
- CLI (`python -m flytbase_security.reasoning`) supporting `analyze-dataset` and `ask` over SQLite.

---

## 4. Technologies and Dependencies

Verified inside `.venv` (`Python 3.12.10`, `SQLite 3.49.1` with `FTS5`):

| Package | Installed Version | Purpose |
|---|---|---|
| `pydantic` | `2.14.4` | Domain & config schema validation |
| `pydantic-settings` | `2.16.3` | `.env` configuration overrides |
| `PyYAML` | `6.0.4` | YAML configuration loading (`config/settings.yaml`) |
| `pillow` | `11.3.0` | Image verification, resizing, synthetic rendering, bounding-box annotation |
| `opencv-python-headless` | `4.14.0.94` | Video reading and frame extraction |
| `ultralytics` | `8.4.225` | Pretrained YOLO object detection (`torch 2.15.0`, `torchvision 0.29.2`, `numpy 2.5.5`, `opencv-python 5.1.0.95`) |
| `pytest` | `8.4.2` | Offline unit & pipeline test suite |

Gemini (`google-genai`), LangChain, and FastAPI are intentionally not installed in Phases 1–4.

---

## 5. Dataset and Simulation

- **Simulated Patrol Datasets:** Stored transiently under `data/simulated_patrols/` (gitignored) with `frames/`, `telemetry/`, and `manifest.json`. Identical `(scenario, seed)` inputs produce byte-identical telemetry JSON and deterministic image hashes.
- **Role in Testing:** Synthetic 2D schematic frames test telemetry synchronization, non-destructive resizing, cumulative loitering dwell checks, SQLite persistence, and mocked detection pipelines. They are **not** used to claim visual detection accuracy.

---

## 6. YOLO Model and Licensing

- **Selected Pretrained Model:** `yolo26n.pt` (`5,544,453` bytes, stored locally at `models/yolo26n.pt`, gitignored), downloaded only on demand when `--download-weights` / `auto_download: true` is enabled. No custom training was performed.
- **Model & Framework License:** Ultralytics (`8.4.225`) source code and pretrained COCO weights (`yolo26n.pt`) are licensed under **AGPL-3.0** (free for research/open-source under AGPL-3.0 terms; closed commercial deployment requires an Ultralytics Enterprise License).
- **Evaluation Sample Images:** Real sample detection checks used `bus.jpg` and `zidane.jpg` directly from the installed `ultralytics` package (`ultralytics/assets/`). These bundled demo assets are used solely for local inference verification and are not committed to the repository; third-party image copyrights remain with their respective owners.

---

## 7. Actual Detection Results

Evaluated via `.\.venv\Scripts\python.exe -m flytbase_security.ai.yolo_cli` on CPU (`yolo:yolo26n.pt`, `conf=0.25`, `iou=0.45`):

1. **Real Sample Photo — `bus.jpg`** (`Device: cpu`, `Inference: 6250.15 ms` including cold first-frame initialization):
   - `bus` (`conf=0.8806`) `bbox=(0.000, 0.213, 0.992, 0.695)`
   - `person` (`conf=0.8720`) `bbox=(0.060, 0.368, 0.297, 0.836)`
   - `person` (`conf=0.8608`) `bbox=(0.275, 0.375, 0.427, 0.797)`
   - `person` (`conf=0.8462`) `bbox=(0.827, 0.365, 1.000, 0.814)`
   - `person` (`conf=0.6562`) `bbox=(0.000, 0.512, 0.074, 0.807)`
2. **Real Sample Photo — `zidane.jpg`** (`Device: cpu`, `Inference: 155.67 ms` warm):
   - `person` (`conf=0.8949`) `bbox=(0.580, 0.056, 0.899, 0.984)`
   - `person` (`conf=0.8533`) `bbox=(0.093, 0.280, 0.781, 0.990)`
3. **Synthetic Schematic Frame — `frm_night_suspicious_activity_s42_0001.jpg`** (`Device: cpu`, `Inference: 110.55 ms` warm):
   - `0` detections (empirically confirming that COCO-pretrained weights do not detect 2D geometric schematics).

---

## 8. Test Results

Full offline test suite executed via `.\.venv\Scripts\python.exe -m pytest -v`:
- **Result:** **`66 passed in 9.86s`**
- `test_config.py` (2), `test_loader.py` (4), `test_models.py` (4), `test_offline_reasoning_and_analyst.py` (5), `test_repository_fts.py` (2), `test_scoring_and_pipeline.py` (2), `test_simulation_models_and_property.py` (12), `test_simulator.py` (8), `test_sync_indexing_and_dataset_processing.py` (10), `test_video_and_image_processing.py` (5), `test_yolo_detector.py` (5), `test_yolo_detector_and_pipeline.py` (7).

---

## 9. Limitations and Future Work

- **No accuracy/precision/recall benchmark:** Sample image runs verify pipeline execution and COCO class mapping only; precision/recall cannot be claimed without a labelled aerial/drone surveillance dataset.
- **Synthetic vs. real imagery gap:** Phase 2 synthetic frames are schematic diagrams unsuitable for evaluating pretrained YOLO detection quality.
- **Offline rule-based reasoning only:** `OfflineSecurityReasoner` synthesizes structured summaries and recommendations deterministically without an LLM/VLM. Live Gemini API VLM integration (`google-genai`), cross-frame object tracking, live drone telemetry streaming, FastAPI, and LangChain are not implemented and remain future work.
- **CPU cold-start overhead:** First-frame CPU inference took `6250.15 ms` due to PyTorch/model initialization before dropping to `110.55–155.67 ms`.

---

## 10. AI Tools Used During Development

- **Antigravity Agentic AI Assistant (Gemini):** Used to plan the phased architecture, scaffold `src/flytbase_security/` modules, author Pydantic schemas, SQLite/FTS5 storage, Phase 2 simulator, Phase 3 OpenCV/sync pipeline, Phase 4 YOLO adapter, Phase 5 offline reasoning & historical analyst, unit tests, and documentation. All code, dependencies, CLI runs, and the 66-test suite were locally executed and verified on Python `3.12.10`.
