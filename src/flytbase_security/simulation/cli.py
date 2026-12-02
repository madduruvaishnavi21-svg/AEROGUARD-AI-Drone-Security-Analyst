"""Command-line runner for generating and inspecting simulated drone patrols."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

from flytbase_security.config import load_settings
from flytbase_security.simulation.models import ScenarioName, SimulationConfig
from flytbase_security.simulation.property_map import PROPERTY_NAME, PROPERTY_ZONES
from flytbase_security.simulation.simulator import DronePatrolSimulator


def build_parser() -> argparse.ArgumentParser:
    """Create the argument parser for the Phase 2 patrol simulator."""
    parser = argparse.ArgumentParser(
        prog="python -m flytbase_security.simulation",
        description="Generate deterministic synthetic drone patrol datasets.",
    )
    parser.add_argument(
        "--list-scenarios",
        action="store_true",
        help="List supported simulation scenarios and property zones, then exit.",
    )
    parser.add_argument(
        "--scenario",
        type=str,
        default=ScenarioName.NORMAL_PATROL.value,
        choices=[s.value for s in ScenarioName],
        help="Scenario to simulate.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Random seed for deterministic telemetry and framing.",
    )
    parser.add_argument(
        "--frames",
        type=int,
        default=6,
        help="Number of sequential frames to generate.",
    )
    parser.add_argument(
        "--interval",
        type=int,
        default=None,
        help="Seconds between consecutive patrol frames.",
    )
    parser.add_argument(
        "--drone-id",
        type=str,
        default=None,
        help="Drone identifier stamped onto telemetry records.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Directory where frames/, telemetry/, and manifest.json are written.",
    )
    parser.add_argument(
        "--inspect",
        action="store_true",
        help="Print sample telemetry JSON for the first generated frame.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the simulation CLI and return exit status."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.list_scenarios:
        print(f"Property: {PROPERTY_NAME}")
        print("Zones:")
        for zone in PROPERTY_ZONES.values():
            restricted_tag = " [RESTRICTED]" if zone.is_restricted else ""
            print(
                f"  - {zone.zone_id} ({zone.display_name}){restricted_tag}: "
                f"({zone.center.latitude:.5f}, {zone.center.longitude:.5f})"
            )
        print("Scenarios:")
        for scenario in ScenarioName:
            print(f"  - {scenario.value}")
        return 0

    settings = load_settings()
    sim_defaults = settings.simulation

    scenario = ScenarioName(args.scenario)
    seed = args.seed if args.seed is not None else sim_defaults.default_seed
    step_seconds = (
        args.interval if args.interval is not None else sim_defaults.default_step_seconds
    )
    drone_id = args.drone_id or sim_defaults.default_drone_id
    output_dir = args.output_dir or (
        sim_defaults.output_root / f"{scenario.value}_seed{seed}"
    )

    config = SimulationConfig(
        scenario=scenario,
        seed=seed,
        drone_id=drone_id,
        num_frames=args.frames,
        step_seconds=step_seconds,
        image_width=sim_defaults.frame_width,
        image_height=sim_defaults.frame_height,
        output_dir=output_dir,
    )

    manifest = DronePatrolSimulator().run(config)
    print(f"Generated run '{manifest.run_id}' in {output_dir}")
    print(f"Property: {manifest.property_name} | Frames: {manifest.frame_count}")
    print(f"Manifest: {output_dir / 'manifest.json'}")

    if args.inspect and manifest.entries:
        first_entry = manifest.entries[0]
        telemetry_path = output_dir / first_entry.telemetry_rel_path
        print("\nSample telemetry (frame 0):")
        print(telemetry_path.read_text(encoding="utf-8"))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
