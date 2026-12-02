# AEROGUARD AI – 3–5 Minute Demo Recording Guide

This guide provides the exact Windows PowerShell commands, recording sequence, and voice-over script covering **Phases 1–5** of **AEROGUARD AI – Intelligent Drone Security Analyst**.

---

## Pre-Recording Checklist

1. Open Windows Terminal / PowerShell in:
   ```powershell
   cd "C:\Users\vaish\OneDrive\Documents\FlytBase-Drone-Security-Agent"
   ```
2. Increase terminal font size (`14–16 pt`) so output is legible in the recording.
3. Optional clean slate for fresh demo artifacts:
   ```powershell
   Remove-Item -ErrorAction SilentlyContinue .\data\db\demo_recording.db
   ```
4. Confirm `.venv` works offline with **no API keys** set.

---

## Recording Sequence & Exact PowerShell Commands (4:15 Target)

### Segment 1 (0:00 – 0:40) — Phase 1 Baseline & Full Offline Test Suite
```powershell
.\.venv\Scripts\python.exe --version
.\.venv\Scripts\python.exe -m pytest -v
```
**What to show:** Python `3.12.10` and `66 passed` across all unit tests (Pydantic schemas, `FrameLoader`, SQLite `FTS5`, deterministic scoring, simulation, OpenCV processing, mocked YOLO, and offline reasoning).

### Segment 2 (0:40 – 1:30) — Phase 2 Deterministic Drone Simulation & Telemetry
```powershell
.\.venv\Scripts\python.exe -m flytbase_security.simulation --list-scenarios
.\.venv\Scripts\python.exe -m flytbase_security.simulation --scenario person_loitering_main_gate --seed 42 --frames 4 --interval 10 --inspect
```
**What to show:** The four fixed property zones (`main_gate`, `parking_area`, `warehouse`, `restricted_perimeter`), the five reproducible scenarios, and the generated `DroneTelemetry` JSON (GPS lat/lon, altitude, speed, heading, UTC timestamp, `zone_id`, and `synthetic: true` flag).

### Segment 3 (1:30 – 2:20) — Phase 3 Video/Frame Processing & Duplicate-Safe Indexing
```powershell
.\.venv\Scripts\python.exe -m flytbase_security.processing --dataset .\data\simulated_patrols\person_loitering_main_gate_seed42 --db-path .\data\db\demo_recording.db
.\.venv\Scripts\python.exe -m flytbase_security.processing --dataset .\data\simulated_patrols\person_loitering_main_gate_seed42 --db-path .\data\db\demo_recording.db
```
**What to show:**
- First run indexes `4` frames and verifies `Cumulative loitering dwell verified: True` (`dwell=0s`, `10s`, `20s`, `30s`).
- Second run reports `Indexed: 0 | Skipped duplicates: 4`, proving idempotent SQLite indexing.

### Segment 4 (2:20 – 3:20) — Phase 4 Real YOLO Object Detection vs. Synthetic Contrast
```powershell
.\.venv\Scripts\python.exe -m flytbase_security.ai.yolo_cli --images .\.venv\Lib\site-packages\ultralytics\assets\bus.jpg .\.venv\Lib\site-packages\ultralytics\assets\zidane.jpg .\data\simulated_patrols\person_loitering_main_gate_seed42\frames\frm_person_loitering_main_gate_s42_0001.jpg --annotate-dir .\data\annotations\demo_recording --db-path .\data\db\demo_recording.db
```
**What to show:**
- Real photos (`bus.jpg`, `zidane.jpg`): `yolo26n.pt` detects `bus` and `person` classes with confidence scores, normalized bounding boxes, and inference timings, and saves annotated JPEG copies.
- Synthetic schematic frame (`frm_person_loitering_main_gate_s42_0001.jpg`): returns `0` detections, demonstrating honest separation between synthetic workflow testing and real visual detection.
- Optionally open `.\data\annotations\demo_recording\frm_eval_0001_bus_annotated.jpg` briefly to show bounding boxes.

### Segment 5 (3:20 – 4:30) — Phase 5 Offline Security Reasoning & SQLite Historical Q&A
```powershell
.\.venv\Scripts\python.exe -m flytbase_security.reasoning analyze-dataset --dataset .\data\simulated_patrols\person_loitering_main_gate_seed42 --db-path .\data\db\demo_recording.db
.\.venv\Scripts\python.exe -m flytbase_security.reasoning analyze-dataset --dataset .\data\simulated_patrols\night_suspicious_activity_seed42 --db-path .\data\db\demo_recording.db
.\.venv\Scripts\python.exe -m flytbase_security.reasoning ask --query "What happened at main_gate with dwell?" --zone-id main_gate --db-path .\data\db\demo_recording.db
.\.venv\Scripts\python.exe -m flytbase_security.reasoning ask --query "restricted perimeter after-hours" --db-path .\data\db\demo_recording.db
```
**What to show:**
- Explainable event scoring (`INFO 0/100` -> `LOW 35/100` for loitering; `LOW 25/100` -> `HIGH 75/100` for night restricted perimeter with `RESTRICTED_ZONE_ACTIVITY`, `AFTER_HOURS_ACTIVITY`, `VISUAL_RISK_CUES`, `RECENT_ZONE_CORRELATION`).
- Correlated prior event IDs (`supporting_event_ids`), priority-ranked operator actions (`routine`, `dispatch`, `escalate`), and SQLite `FTS5` historical Q&A citing exact `event_id`s.

---

## Voice-Over Script

- **0:00 – 0:40 (Intro & Phase 1 Verification):**
  "Hi, this is a walkthrough of AEROGUARD AI, a modular Python drone security analyst built around FlytBase patrol workflows. Across Phases 1 through 5, we built Pydantic domain models, a deterministic rule-based scorer, SQLite with FTS5 search, a reproducible patrol simulator, OpenCV frame processing, Ultralytics YOLO detection, and an offline reasoning layer. Let's start by running the full offline test suite—all 66 unit tests pass without needing any external API keys."

- **0:40 – 1:30 (Phase 2 Simulation):**
  "In Phase 2, we model a fixed four-zone property—Main Gate, Parking Area, Warehouse, and Restricted Perimeter—with five reproducible scenarios. Running the `person_loitering_main_gate` scenario with seed 42 generates timestamped telemetry records with GPS coordinates, altitude, speed, heading, and clearly labelled synthetic schematic frames."

- **1:30 – 2:20 (Phase 3 Processing & Indexing):**
  "In Phase 3, our OpenCV and Pillow processing pipeline validates image integrity, verifies strictly increasing cumulative dwell time across the loitering sequence—0, 10, 20, and 30 seconds—and indexes frames into SQLite. Running the same command again skips all four frames as duplicates."

- **2:20 – 3:20 (Phase 4 YOLO Detection):**
  "In Phase 4, `YOLOObjectDetector` wraps Ultralytics `yolo26n.pt` behind our `ObjectDetector` protocol, independently of any VLM. On real sample photos like `bus.jpg` and `zidane.jpg`, it detects buses and people with normalized bounding boxes and saves annotated copies. On our synthetic 2D schematic frame, it honestly reports zero detections—showing why we separate synthetic pipeline verification from real photo evaluation."

- **3:20 – 4:30 (Phase 5 Offline Reasoning & Wrap-Up):**
  "Finally, Phase 5 implements `OfflineSecurityReasoner` for our `VisualReasoner` protocol and `SecurityAnalystService` for incident reports and SQLite FTS5 Q&A. Analyzing our loitering and night-perimeter datasets produces transparent rule breakdowns, links prior zone events, and recommends concrete `dispatch` or `escalate` actions. Querying 'restricted perimeter after-hours' retrieves the matching `HIGH` severity events with exact event IDs. Live Gemini VLM reasoning, FastAPI, and real-time drone streaming remain cleanly decoupled as future Phase 6 work. Thank you."
