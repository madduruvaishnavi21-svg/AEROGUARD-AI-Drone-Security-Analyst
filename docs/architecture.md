# AEROGUARD AI – System Architecture

AEROGUARD AI is structured as a modular `src/`-layout Python system (`src/flytbase_security/`) separating simulation, media ingestion, telemetry synchronization, frame-level object detection, deterministic rule-based security scoring, and SQLite + FTS5 persistence.

## High-Level Component Diagram

```mermaid
flowchart TD
    subgraph P2["Phase 2: Deterministic Simulation"]
        PM["Property Map (4 Fixed Zones)"] --> SIM["DronePatrolSimulator (Seeded RNG)"]
        SC["5 Reproducible Scenarios"] --> SIM
        REN["SyntheticFrameRenderer (Pillow HUD)"] --> SIM
        SIM --> DS["Dataset (frames/, telemetry/, manifest.json)"]
    end

    subgraph P3["Phase 3: Video & Frame Processing"]
        VID["Video Files (MP4 / AVI / MOV / MKV)"] --> VI["VideoIngestor (OpenCV)"]
        TEL["DroneTelemetry Stream / JSON"] --> TS["TelemetrySynchronizer (Timestamp Tolerance)"]
        VI --> TS
        DS --> FL["FrameLoader (SHA-256 & Image Integrity)"]
        FL --> IP["ImageProcessor (Non-Destructive Resize)"]
        TS --> IP
        IP --> FI["FrameIndexer (Duplicate-Safe Frame IDs)"]
    end

    subgraph P4["Phase 4: Object Detection (Frame-Level)"]
        IP -->|"LoadedFrame / ProcessedFrame"| OD["ObjectDetector Protocol"]
        OD --> YOLO["YOLOObjectDetector (yolo26n.pt, CPU/GPU)"]
        YOLO --> DP["DetectionPipeline"]
        DP --> ANN["annotate_frame_image (Optional JPEG Output)"]
    end

    subgraph P1["Phase 1 & 5: Reasoning, Scoring, Analyst & Storage"]
        FI --> REPO["SecurityRepository (SQLite + FTS5)"]
        DP --> REPO
        OD --> SP["SecurityPipeline (Offline-Testable)"]
        VR["VisualReasoner Protocol"] --> OVR["OfflineSecurityReasoner (No API Key)"]
        OVR --> SP
        SP --> SCORE["RuleBasedSecurityScorer (Explainable Rules)"]
        SCORE --> REPO
        REPO --> FTS["SQLite FTS5 Search & Event History"]
        REPO --> ANA["SecurityAnalystService (Incident Reports, Actions, Historical Q&A)"]
        FTS --> ANA
    end
```

## Architectural Boundaries

1. **Separated AI Protocols (`ai/interfaces.py`):**
   - `ObjectDetector`: Frame-level bounding-box detection (implemented by `YOLOObjectDetector` in Phase 4).
   - `VisualReasoner`: Contextual scene/activity reasoning (implemented offline by `OfflineSecurityReasoner` in Phase 5; live Gemini VLM via `google-genai` remains future work when an API key is configured). Neither YOLO nor `OfflineSecurityReasoner` claims persistent cross-frame object tracking.
2. **Pydantic Domain Schemas (`models/` & `reasoning/models.py`):**
   - `DroneTelemetry`, `GeoCoordinate`, `ImageMetadata`, `FrameRecord`, `LoadedFrame`, `BoundingBox`, `DetectedObject`, `DetectionResult`, `VisualReasoningResult`, `SecurityScore`, `SecurityEvent`, `EventSearchHit`, `IncidentRecommendation`, `IncidentReport`, and `HistoricalQueryResult`.
3. **Deterministic Rule-Based Scoring & Recommendations (`scoring/rules.py`, `reasoning/analyst.py`):**
   - Evaluates confidence-filtered detections, restricted patrol zones, UTC after-hours windows, visual risk cues, and recent correlated zone events (`supporting_event_ids`) to emit explainable `ScoringReason`s and priority-tagged `IncidentRecommendation`s.
4. **Duplicate-Safe SQLite + FTS5 Storage (`storage/`):**
   - `telemetry`, `frames`, `detections`, `detection_runs` (recording zero-detection scans and preventing duplicate inference), `security_events`, and `security_events_fts` (`FTS5` BM25 full-text search).
5. **Non-Destructive Media Handling (`processing/`):**
   - Original source images and simulated datasets are never mutated; resizing and bounding-box annotations operate on in-memory copies or separate output directories.
