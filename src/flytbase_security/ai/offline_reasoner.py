"""Offline rule-based implementation of the VisualReasoner protocol."""

from __future__ import annotations

from collections import Counter
from typing import Sequence

from flytbase_security.config import ScoringConfig, ZonesConfig
from flytbase_security.models.detection import DetectionResult, VisualReasoningResult
from flytbase_security.models.event import SecurityEvent
from flytbase_security.models.frame import LoadedFrame


class OfflineReasoningError(ValueError):
    """Raised when frame or detection inputs are invalid for reasoning."""


class OfflineSecurityReasoner:
    """Deterministic, API-key-free VisualReasoner using detections, telemetry, and history.

    This component does not call an external VLM or claim photorealistic scene
    understanding or cross-frame object tracking. It synthesizes structured context
    from object detections, drone telemetry, zone sensitivity, and recent SQLite events.
    """

    def __init__(
        self,
        scoring_config: ScoringConfig | None = None,
        zones_config: ZonesConfig | None = None,
    ) -> None:
        self._scoring = scoring_config or ScoringConfig()
        self._zones = zones_config or ZonesConfig()

    @property
    def name(self) -> str:
        """Identifier of this offline reasoning backend."""
        return "offline-rule-reasoner"

    def reason(
        self,
        frame: LoadedFrame,
        detections: DetectionResult,
        recent_events: Sequence[SecurityEvent] = (),
    ) -> VisualReasoningResult:
        """Synthesize contextual scene reasoning offline without external APIs."""
        if frame is None or detections is None:
            raise OfflineReasoningError("Both frame and detections are required.")
        if detections.frame_id != frame.frame_id:
            raise OfflineReasoningError(
                f"Frame ID mismatch: frame='{frame.frame_id}' vs "
                f"detections='{detections.frame_id}'."
            )

        telemetry = frame.telemetry
        qualifying = [
            obj
            for obj in detections.objects
            if obj.confidence >= self._scoring.min_detection_confidence
        ]
        counts = Counter(obj.label.lower() for obj in qualifying)

        activities: list[str] = []
        risk_cues: list[str] = []
        missing_context: list[str] = []

        if telemetry.location is None:
            missing_context.append("gps_location_missing")
        if telemetry.altitude_m is None:
            missing_context.append("altitude_missing")
        if telemetry.speed_mps is None:
            missing_context.append("speed_missing")
        if not recent_events:
            missing_context.append("no_prior_zone_history")

        person_count = counts.get("person", 0)
        vehicle_count = sum(
            counts.get(lbl, 0)
            for lbl in ("vehicle", "car", "truck", "van", "bus", "motorcycle", "bicycle")
        )

        if person_count > 0:
            activities.append("person_present")
        if vehicle_count > 0:
            activities.append("vehicle_present")

        dwell_raw = telemetry.metadata.get("dwell_seconds")
        dwell_seconds = int(dwell_raw) if isinstance(dwell_raw, (int, float)) else 0
        if telemetry.patrol_mode == "dwell_monitoring" or dwell_seconds > 0:
            activities.append("extended_dwell_monitoring")
            if dwell_seconds >= 20:
                risk_cues.append(f"prolonged_dwell_{dwell_seconds}s")

        is_restricted = telemetry.zone_id in self._zones.restricted_zones or bool(
            telemetry.metadata.get("is_restricted_zone", False)
        )
        is_after_hours = self._is_after_hours(telemetry.timestamp.hour) or (
            telemetry.metadata.get("lighting") == "night"
        )

        has_actor_or_dwell = bool(
            person_count > 0
            or vehicle_count > 0
            or telemetry.patrol_mode in {"dwell_monitoring", "night_overwatch", "perimeter_alert_hover"}
        )

        if is_restricted and has_actor_or_dwell:
            risk_cues.append("restricted_zone_presence")
        if is_after_hours and has_actor_or_dwell:
            risk_cues.append("after_hours_activity")

        same_zone_recent = [
            evt for evt in recent_events if evt.zone_id == telemetry.zone_id
        ]
        if same_zone_recent and has_actor_or_dwell:
            activities.append("recurring_zone_activity")
            risk_cues.append("repeated_zone_events")

        if not activities:
            activities.append("routine_clear_patrol")

        scene_summary = self._compose_summary(
            zone_id=telemetry.zone_id,
            timestamp_iso=telemetry.timestamp.isoformat(),
            patrol_mode=telemetry.patrol_mode,
            counts=counts,
            is_restricted=is_restricted,
            is_after_hours=is_after_hours,
            dwell_seconds=dwell_seconds,
            recent_count=len(same_zone_recent),
            is_synthetic=bool(telemetry.metadata.get("synthetic", False)),
        )

        return VisualReasoningResult(
            frame_id=frame.frame_id,
            model_name=self.name,
            scene_summary=scene_summary,
            observed_activities=activities,
            risk_cues=risk_cues,
            raw_metadata={
                "offline": True,
                "detector_name": detections.detector_name,
                "qualifying_detection_count": len(qualifying),
                "total_detection_count": len(detections.objects),
                "recent_zone_event_count": len(same_zone_recent),
                "missing_context": missing_context,
            },
        )

    def _is_after_hours(self, hour_utc: int) -> bool:
        start = self._scoring.after_hours_start_utc
        end = self._scoring.after_hours_end_utc
        if start <= end:
            return start <= hour_utc < end
        return hour_utc >= start or hour_utc < end

    @staticmethod
    def _compose_summary(
        *,
        zone_id: str,
        timestamp_iso: str,
        patrol_mode: str,
        counts: Counter[str],
        is_restricted: bool,
        is_after_hours: bool,
        dwell_seconds: int,
        recent_count: int,
        is_synthetic: bool,
    ) -> str:
        parts: list[str] = [
            f"Zone '{zone_id}' at {timestamp_iso} ({patrol_mode})"
        ]
        if counts:
            det_text = ", ".join(
                f"{count} {label}" for label, count in sorted(counts.items())
            )
            parts.append(f"detected {det_text}")
        else:
            parts.append("no qualifying object detections")

        context_flags: list[str] = []
        if is_restricted:
            context_flags.append("restricted zone")
        if is_after_hours:
            context_flags.append("after-hours/night window")
        if dwell_seconds > 0:
            context_flags.append(f"cumulative dwell {dwell_seconds}s")
        if recent_count > 0:
            context_flags.append(f"{recent_count} prior zone event(s)")
        if is_synthetic:
            context_flags.append("synthetic simulation frame")

        if context_flags:
            parts.append("context: " + "; ".join(context_flags))

        return ". ".join(parts) + "."
