"""Reproducible drone patrol scenario definitions."""

from __future__ import annotations

import random
from datetime import datetime, timezone

from flytbase_security.simulation.models import (
    ScenarioName,
    ScenarioStep,
    SimulatedActor,
)
from flytbase_security.simulation.property_map import PATROL_ROUTE_ORDER

DEFAULT_SCENARIO_START_TIMES: dict[ScenarioName, datetime] = {
    ScenarioName.NORMAL_PATROL: datetime(2026, 12, 2, 14, 0, 0, tzinfo=timezone.utc),
    ScenarioName.VEHICLE_ARRIVING_MAIN_GATE: datetime(
        2026, 12, 2, 15, 30, 0, tzinfo=timezone.utc
    ),
    ScenarioName.PERSON_ENTERING_RESTRICTED_AREA: datetime(
        2026, 12, 2, 16, 45, 0, tzinfo=timezone.utc
    ),
    ScenarioName.PERSON_LOITERING_MAIN_GATE: datetime(
        2026, 12, 2, 18, 10, 0, tzinfo=timezone.utc
    ),
    ScenarioName.NIGHT_SUSPICIOUS_ACTIVITY: datetime(
        2026, 12, 2, 23, 30, 0, tzinfo=timezone.utc
    ),
}


def default_start_time_for(scenario: ScenarioName) -> datetime:
    """Return the canonical UTC start time for a scenario."""
    return DEFAULT_SCENARIO_START_TIMES[scenario]


def build_scenario_steps(
    *,
    scenario: ScenarioName,
    num_frames: int,
    step_seconds: int,
    rng: random.Random,
) -> list[ScenarioStep]:
    """Generate ordered ScenarioStep blueprints for a scenario."""
    if scenario == ScenarioName.NORMAL_PATROL:
        return _normal_patrol_steps(num_frames, rng)
    if scenario == ScenarioName.VEHICLE_ARRIVING_MAIN_GATE:
        return _vehicle_arriving_main_gate_steps(num_frames, rng)
    if scenario == ScenarioName.PERSON_ENTERING_RESTRICTED_AREA:
        return _person_entering_restricted_area_steps(num_frames, rng)
    if scenario == ScenarioName.PERSON_LOITERING_MAIN_GATE:
        return _person_loitering_main_gate_steps(num_frames, step_seconds, rng)
    if scenario == ScenarioName.NIGHT_SUSPICIOUS_ACTIVITY:
        return _night_suspicious_activity_steps(num_frames, rng)
    raise ValueError(f"Unsupported scenario: {scenario}")


def _progress(index: int, total: int) -> float:
    if total <= 1:
        return 1.0
    return index / (total - 1)


def _normal_patrol_steps(num_frames: int, rng: random.Random) -> list[ScenarioStep]:
    steps: list[ScenarioStep] = []
    for idx in range(num_frames):
        zone_id = PATROL_ROUTE_ORDER[idx % len(PATROL_ROUTE_ORDER)]
        actors: list[SimulatedActor] = []
        if zone_id == "parking_area":
            actors.append(
                SimulatedActor(
                    actor_id="veh_parked_01",
                    kind="vehicle",
                    label="parked sedan",
                    norm_x=round(0.32 + rng.uniform(-0.02, 0.02), 3),
                    norm_y=0.52,
                    heading_deg=90.0,
                    note="authorized parked vehicle",
                )
            )
        steps.append(
            ScenarioStep(
                step_index=idx,
                zone_id=zone_id,
                patrol_mode="scheduled_patrol",
                lighting="day",
                nominal_speed_mps=6.5,
                actors=actors,
                scene_note=f"Routine daytime patrol sweep over {zone_id}.",
            )
        )
    return steps


def _vehicle_arriving_main_gate_steps(
    num_frames: int, rng: random.Random
) -> list[ScenarioStep]:
    steps: list[ScenarioStep] = []
    for idx in range(num_frames):
        t = _progress(idx, num_frames)
        # Vehicle moves from road approach (y=0.82) toward gate barrier (y=0.52).
        veh_y = round(0.82 - 0.30 * min(1.0, t * 1.25), 3)
        veh_x = round(0.50 + rng.uniform(-0.015, 0.015), 3)
        stage = "approaching gate" if t < 0.6 else "stopped at main gate barrier"
        steps.append(
            ScenarioStep(
                step_index=idx,
                zone_id="main_gate",
                patrol_mode="gate_inspection",
                lighting="day",
                nominal_speed_mps=2.5 if t < 0.6 else 0.8,
                actors=[
                    SimulatedActor(
                        actor_id="veh_arriving_01",
                        kind="vehicle",
                        label="delivery van",
                        norm_x=veh_x,
                        norm_y=veh_y,
                        heading_deg=0.0,
                        note=stage,
                    )
                ],
                scene_note=f"Vehicle {stage} at main_gate.",
            )
        )
    return steps


def _person_entering_restricted_area_steps(
    num_frames: int, rng: random.Random
) -> list[ScenarioStep]:
    steps: list[ScenarioStep] = []
    for idx in range(num_frames):
        t = _progress(idx, num_frames)
        # Person crosses from outside fence line (x=0.22) inside restricted zone (x=0.64).
        person_x = round(0.22 + 0.42 * t + rng.uniform(-0.01, 0.01), 3)
        person_y = round(0.56 + rng.uniform(-0.02, 0.02), 3)
        phase = (
            "approaching perimeter boundary"
            if t < 0.35
            else "crossing into restricted perimeter"
        )
        steps.append(
            ScenarioStep(
                step_index=idx,
                zone_id="restricted_perimeter",
                patrol_mode="perimeter_alert_hover",
                lighting="day",
                nominal_speed_mps=3.2,
                actors=[
                    SimulatedActor(
                        actor_id="per_intruder_01",
                        kind="person",
                        label="person",
                        norm_x=min(0.90, max(0.10, person_x)),
                        norm_y=person_y,
                        heading_deg=90.0,
                        note=phase,
                    )
                ],
                scene_note=f"Person {phase} in restricted_perimeter.",
            )
        )
    return steps


def _person_loitering_main_gate_steps(
    num_frames: int, step_seconds: int, rng: random.Random
) -> list[ScenarioStep]:
    steps: list[ScenarioStep] = []
    for idx in range(num_frames):
        dwell = idx * step_seconds
        jitter_x = rng.uniform(-0.025, 0.025)
        jitter_y = rng.uniform(-0.02, 0.02)
        steps.append(
            ScenarioStep(
                step_index=idx,
                zone_id="main_gate",
                patrol_mode="dwell_monitoring",
                lighting="day",
                nominal_speed_mps=1.2,
                dwell_seconds=dwell,
                actors=[
                    SimulatedActor(
                        actor_id="per_loiter_01",
                        kind="person",
                        label="person",
                        norm_x=round(0.38 + jitter_x, 3),
                        norm_y=round(0.60 + jitter_y, 3),
                        heading_deg=45.0,
                        note=f"loitering ({dwell}s dwell)",
                    )
                ],
                scene_note=(
                    f"Person remaining near main_gate pedestrian entrance "
                    f"(cumulative dwell {dwell}s)."
                ),
            )
        )
    return steps


def _night_suspicious_activity_steps(
    num_frames: int, rng: random.Random
) -> list[ScenarioStep]:
    steps: list[ScenarioStep] = []
    night_zones = ("warehouse", "restricted_perimeter")
    for idx in range(num_frames):
        zone_id = night_zones[idx % len(night_zones)]
        t = _progress(idx, num_frames)
        actors = [
            SimulatedActor(
                actor_id="per_night_01",
                kind="person",
                label="person",
                norm_x=round(0.45 + 0.14 * t + rng.uniform(-0.02, 0.02), 3),
                norm_y=round(0.58 + rng.uniform(-0.02, 0.02), 3),
                heading_deg=110.0,
                note="after-hours movement",
            )
        ]
        if zone_id == "warehouse":
            actors.append(
                SimulatedActor(
                    actor_id="veh_night_01",
                    kind="vehicle",
                    label="unscheduled van",
                    norm_x=round(0.70 + rng.uniform(-0.015, 0.015), 3),
                    norm_y=0.64,
                    heading_deg=270.0,
                    note="headlights on near loading bay",
                )
            )
        steps.append(
            ScenarioStep(
                step_index=idx,
                zone_id=zone_id,
                patrol_mode="night_overwatch",
                lighting="night",
                nominal_speed_mps=4.5,
                actors=actors,
                scene_note=f"After-hours suspicious activity observed in {zone_id}.",
            )
        )
    return steps
