"""Fixed fictional property definition and geodesic patrol helpers."""

from __future__ import annotations

import math

from flytbase_security.models.telemetry import GeoCoordinate
from flytbase_security.simulation.models import PropertyZoneSpec

PROPERTY_NAME = "AeroGuard Logistics & Research Campus"

# Fixed fictional industrial campus centered near (37.4219, -122.0840).
PROPERTY_ZONES: dict[str, PropertyZoneSpec] = {
    "main_gate": PropertyZoneSpec(
        zone_id="main_gate",
        display_name="Main Gate",
        center=GeoCoordinate(latitude=37.42120, longitude=-122.08480),
        radius_m=30.0,
        patrol_altitude_m=28.0,
        is_restricted=False,
        description="Primary vehicle & pedestrian entry checkpoint with barrier arm.",
    ),
    "parking_area": PropertyZoneSpec(
        zone_id="parking_area",
        display_name="Parking Area",
        center=GeoCoordinate(latitude=37.42175, longitude=-122.08410),
        radius_m=45.0,
        patrol_altitude_m=35.0,
        is_restricted=False,
        description="Employee and visitor surface parking lot adjacent to main entrance.",
    ),
    "warehouse": PropertyZoneSpec(
        zone_id="warehouse",
        display_name="Warehouse",
        center=GeoCoordinate(latitude=37.42240, longitude=-122.08335),
        radius_m=50.0,
        patrol_altitude_m=40.0,
        is_restricted=False,
        description="Central storage facility and freight loading bays.",
    ),
    "restricted_perimeter": PropertyZoneSpec(
        zone_id="restricted_perimeter",
        display_name="Restricted Perimeter",
        center=GeoCoordinate(latitude=37.42305, longitude=-122.08455),
        radius_m=35.0,
        patrol_altitude_m=32.0,
        is_restricted=True,
        description="High-security north fence line and restricted utility corridor.",
    ),
}

PATROL_ROUTE_ORDER: tuple[str, ...] = (
    "main_gate",
    "parking_area",
    "warehouse",
    "restricted_perimeter",
)


def get_zone_spec(zone_id: str) -> PropertyZoneSpec:
    """Return a PropertyZoneSpec by ID or raise ValueError for unknown zones."""
    if zone_id not in PROPERTY_ZONES:
        valid = ", ".join(sorted(PROPERTY_ZONES))
        raise ValueError(f"Unknown property zone '{zone_id}'. Valid zones: {valid}")
    return PROPERTY_ZONES[zone_id]


def offset_coordinate(
    origin: GeoCoordinate,
    *,
    north_m: float,
    east_m: float,
) -> GeoCoordinate:
    """Compute a new GeoCoordinate offset in meters from an origin point."""
    meters_per_deg_lat = 111_320.0
    meters_per_deg_lon = 111_320.0 * math.cos(math.radians(origin.latitude))
    lat = origin.latitude + (north_m / meters_per_deg_lat)
    lon = origin.longitude + (east_m / max(meters_per_deg_lon, 1e-6))
    return GeoCoordinate(latitude=round(lat, 6), longitude=round(lon, 6))


def bearing_degrees(start: GeoCoordinate, end: GeoCoordinate) -> float:
    """Calculate compass bearing in degrees [0, 360) from start to end."""
    lat1 = math.radians(start.latitude)
    lat2 = math.radians(end.latitude)
    d_lon = math.radians(end.longitude - start.longitude)

    y = math.sin(d_lon) * math.cos(lat2)
    x = math.cos(lat1) * math.sin(lat2) - math.sin(lat1) * math.cos(lat2) * math.cos(d_lon)
    if abs(x) < 1e-12 and abs(y) < 1e-12:
        return 0.0
    bearing = (math.degrees(math.atan2(y, x)) + 360.0) % 360.0
    return round(bearing, 2) % 360.0
