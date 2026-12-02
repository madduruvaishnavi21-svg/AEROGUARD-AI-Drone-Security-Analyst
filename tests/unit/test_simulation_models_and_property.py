"""Unit tests for property zones, geodesic helpers, and simulation configs."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from flytbase_security.models.telemetry import GeoCoordinate
from flytbase_security.simulation.models import ScenarioName, SimulationConfig
from flytbase_security.simulation.property_map import (
    PROPERTY_ZONES,
    bearing_degrees,
    get_zone_spec,
    offset_coordinate,
)


def test_fixed_property_contains_required_zones() -> None:
    """Property map defines all four required security zones."""
    assert set(PROPERTY_ZONES.keys()) == {
        "main_gate",
        "parking_area",
        "warehouse",
        "restricted_perimeter",
    }
    assert PROPERTY_ZONES["restricted_perimeter"].is_restricted is True
    assert PROPERTY_ZONES["main_gate"].is_restricted is False


def test_unknown_zone_raises_value_error() -> None:
    """Requesting an unknown zone ID fails explicitly."""
    with pytest.raises(ValueError, match="Unknown property zone"):
        get_zone_spec("helipad_unknown")


def test_geodesic_offset_and_bearing() -> None:
    """Northward offset produces a higher latitude and ~0 degree bearing."""
    origin = GeoCoordinate(latitude=37.4212, longitude=-122.0848)
    north_point = offset_coordinate(origin, north_m=50.0, east_m=0.0)

    assert north_point.latitude > origin.latitude
    assert abs(north_point.longitude - origin.longitude) < 1e-6
    assert bearing_degrees(origin, north_point) == 0.0


@pytest.mark.parametrize(
    "kwargs",
    [
        {"num_frames": 0},
        {"num_frames": -3},
        {"step_seconds": 0},
        {"seed": -1},
        {"drone_id": "   "},
        {"scenario": "unknown_scenario"},
        {"image_width": 100},
        {"image_height": 100},
    ],
)
def test_invalid_simulation_configurations_rejected(kwargs: dict) -> None:
    """Invalid SimulationConfig inputs raise Pydantic ValidationError."""
    with pytest.raises(ValidationError):
        SimulationConfig(**kwargs)


def test_valid_simulation_config_defaults() -> None:
    """Default SimulationConfig resolves cleanly."""
    cfg = SimulationConfig()
    assert cfg.scenario == ScenarioName.NORMAL_PATROL
    assert cfg.seed == 42
