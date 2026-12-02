"""Deterministic drone patrol simulator generating datasets for Phase 1 ingestion."""

from __future__ import annotations

import random
from datetime import timedelta
from pathlib import Path

from flytbase_security.config import IngestionConfig
from flytbase_security.ingestion.loader import FrameLoader
from flytbase_security.models.telemetry import DroneTelemetry, GeoCoordinate
from flytbase_security.simulation.models import (
    DatasetEntry,
    SimulationConfig,
    SimulationManifest,
)
from flytbase_security.simulation.property_map import (
    PROPERTY_NAME,
    bearing_degrees,
    get_zone_spec,
    offset_coordinate,
)
from flytbase_security.simulation.renderer import SyntheticFrameRenderer
from flytbase_security.simulation.scenarios import (
    build_scenario_steps,
    default_start_time_for,
)


class DronePatrolSimulator:
    """Generates reproducible telemetry + synthetic surveillance image datasets."""

    def __init__(
        self,
        *,
        renderer: SyntheticFrameRenderer | None = None,
        loader: FrameLoader | None = None,
    ) -> None:
        self._renderer = renderer or SyntheticFrameRenderer()
        self._loader = loader or FrameLoader(IngestionConfig())

    def run(self, config: SimulationConfig) -> SimulationManifest:
        """Execute a deterministic patrol simulation and persist a structured dataset."""
        rng = random.Random(config.seed)
        start_time = config.start_time or default_start_time_for(config.scenario)
        run_id = f"{config.scenario.value}_seed{config.seed}"
        output_root = config.output_dir or (Path("data/simulated_patrols") / run_id)

        frames_dir = output_root / "frames"
        telemetry_dir = output_root / "telemetry"
        frames_dir.mkdir(parents=True, exist_ok=True)
        telemetry_dir.mkdir(parents=True, exist_ok=True)

        steps = build_scenario_steps(
            scenario=config.scenario,
            num_frames=config.num_frames,
            step_seconds=config.step_seconds,
            rng=rng,
        )

        entries: list[DatasetEntry] = []
        previous_location: GeoCoordinate | None = None

        for idx, step in enumerate(steps):
            zone = get_zone_spec(step.zone_id)
            timestamp = start_time + timedelta(seconds=idx * config.step_seconds)
            frame_id = f"frm_{config.scenario.value}_s{config.seed}_{idx + 1:04d}"

            # Deterministic small patrol offset inside the zone radius.
            north_offset = rng.uniform(-zone.radius_m * 0.35, zone.radius_m * 0.35)
            east_offset = rng.uniform(-zone.radius_m * 0.35, zone.radius_m * 0.35)
            location = offset_coordinate(
                zone.center,
                north_m=north_offset,
                east_m=east_offset,
            )

            altitude_m = round(zone.patrol_altitude_m + rng.uniform(-1.5, 1.5), 2)
            speed_mps = round(
                max(0.0, step.nominal_speed_mps + rng.uniform(-0.4, 0.4)), 2
            )
            heading_deg = (
                bearing_degrees(previous_location, location)
                if previous_location is not None and previous_location != location
                else round(rng.uniform(0.0, 359.9), 2)
            )
            previous_location = location

            telemetry = DroneTelemetry(
                frame_id=frame_id,
                drone_id=config.drone_id,
                zone_id=zone.zone_id,
                timestamp=timestamp,
                location=location,
                altitude_m=altitude_m,
                speed_mps=speed_mps,
                heading_deg=heading_deg,
                patrol_mode=step.patrol_mode,
                metadata={
                    "synthetic": True,
                    "scenario": config.scenario.value,
                    "seed": config.seed,
                    "lighting": step.lighting,
                    "is_restricted_zone": zone.is_restricted,
                    "dwell_seconds": step.dwell_seconds,
                    "scene_note": step.scene_note,
                    "simulated_actors": [actor.model_dump() for actor in step.actors],
                },
            )

            image_rel = f"frames/{frame_id}.jpg"
            telemetry_rel = f"telemetry/{frame_id}.json"
            image_path = output_root / image_rel
            telemetry_path = output_root / telemetry_rel

            telemetry_path.write_text(
                telemetry.model_dump_json(indent=2),
                encoding="utf-8",
            )
            self._renderer.render_frame(
                output_path=image_path,
                telemetry=telemetry,
                step=step,
                scenario=config.scenario,
                width=config.image_width,
                height=config.image_height,
            )

            # Verify compatibility with Phase 1 FrameLoader and capture ImageMetadata.
            loaded = self._loader.load_frame(image_path, telemetry_path)

            entries.append(
                DatasetEntry(
                    index=idx,
                    frame_id=frame_id,
                    timestamp=timestamp,
                    zone_id=zone.zone_id,
                    image_rel_path=image_rel,
                    telemetry_rel_path=telemetry_rel,
                    image_metadata=loaded.record.image,
                )
            )

        manifest = SimulationManifest(
            run_id=run_id,
            property_name=PROPERTY_NAME,
            scenario=config.scenario,
            seed=config.seed,
            drone_id=config.drone_id,
            start_time=start_time,
            step_seconds=config.step_seconds,
            frame_count=len(entries),
            synthetic_disclaimer=SyntheticFrameRenderer.DISCLAIMER_TEXT,
            entries=entries,
        )
        manifest_path = output_root / "manifest.json"
        manifest_path.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
        return manifest
