"""Synthetic surveillance frame image generator using Pillow."""

from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from flytbase_security.models.telemetry import DroneTelemetry
from flytbase_security.simulation.models import ScenarioName, ScenarioStep, SimulatedActor


class SyntheticFrameRenderer:
    """Renders clearly labelled synthetic aerial drone frames (not real footage)."""

    DISCLAIMER_TEXT = "SYNTHETIC SIMULATED DRONE FRAME - NOT REAL CAMERA FOOTAGE"

    def render_frame(
        self,
        *,
        output_path: Path,
        telemetry: DroneTelemetry,
        step: ScenarioStep,
        scenario: ScenarioName,
        width: int,
        height: int,
    ) -> Path:
        """Render and save a synthetic JPEG surveillance image."""
        is_night = step.lighting == "night"
        bg_color = (16, 22, 34) if is_night else (74, 96, 78)

        image = Image.new("RGB", (width, height), color=bg_color)
        draw = ImageDraw.Draw(image)
        font = ImageFont.load_default()

        self._draw_zone_backdrop(draw, step.zone_id, width, height, is_night)

        for actor in step.actors:
            self._draw_actor(draw, actor, width, height, is_night, font)

        self._draw_hud_overlay(
            draw=draw,
            telemetry=telemetry,
            step=step,
            scenario=scenario,
            width=width,
            height=height,
            font=font,
        )

        output_path.parent.mkdir(parents=True, exist_ok=True)
        image.save(output_path, format="JPEG", quality=90)
        return output_path

    def _draw_zone_backdrop(
        self,
        draw: ImageDraw.ImageDraw,
        zone_id: str,
        width: int,
        height: int,
        is_night: bool,
    ) -> None:
        road_color = (38, 44, 56) if is_night else (96, 102, 110)
        structure_color = (48, 56, 74) if is_night else (142, 148, 156)
        line_color = (110, 128, 150) if is_night else (225, 220, 175)

        if zone_id == "main_gate":
            # Access road and security barrier line
            draw.rectangle(
                [int(width * 0.35), int(height * 0.14), int(width * 0.65), height],
                fill=road_color,
            )
            draw.rectangle(
                [int(width * 0.22), int(height * 0.42), int(width * 0.34), int(height * 0.56)],
                fill=structure_color,
                outline=line_color,
                width=2,
            )
            draw.line(
                [(int(width * 0.35), int(height * 0.49)), (int(width * 0.65), int(height * 0.49))],
                fill=(220, 70, 70),
                width=4,
            )
        elif zone_id == "parking_area":
            draw.rectangle(
                [int(width * 0.12), int(height * 0.22), int(width * 0.88), int(height * 0.86)],
                fill=road_color,
                outline=line_color,
                width=2,
            )
            for idx in range(1, 6):
                x = int(width * (0.12 + idx * 0.125))
                draw.line(
                    [(x, int(height * 0.26)), (x, int(height * 0.48))],
                    fill=line_color,
                    width=2,
                )
        elif zone_id == "warehouse":
            draw.rectangle(
                [int(width * 0.14), int(height * 0.20), int(width * 0.58), int(height * 0.72)],
                fill=structure_color,
                outline=line_color,
                width=2,
            )
            draw.rectangle(
                [int(width * 0.58), int(height * 0.22), int(width * 0.88), int(height * 0.84)],
                fill=road_color,
            )
        elif zone_id == "restricted_perimeter":
            # Restricted hatched boundary line
            fence_x = int(width * 0.42)
            draw.rectangle(
                [fence_x, int(height * 0.14), width - 12, int(height * 0.88)],
                fill=(42, 24, 28) if is_night else (106, 78, 72),
                outline=(230, 80, 60),
                width=3,
            )
            draw.line(
                [(fence_x, int(height * 0.14)), (fence_x, int(height * 0.88))],
                fill=(245, 190, 50),
                width=4,
            )

    def _draw_actor(
        self,
        draw: ImageDraw.ImageDraw,
        actor: SimulatedActor,
        width: int,
        height: int,
        is_night: bool,
        font: ImageFont.ImageFont,
    ) -> None:
        cx = int(actor.norm_x * width)
        cy = int(actor.norm_y * height)

        if actor.kind == "vehicle":
            box = [cx - 24, cy - 14, cx + 24, cy + 14]
            fill = (170, 195, 225) if is_night else (210, 215, 225)
            draw.rectangle(box, fill=fill, outline=(255, 200, 60), width=2)
            if is_night:
                draw.polygon(
                    [(cx - 24, cy - 8), (cx - 58, cy - 22), (cx - 58, cy + 6)],
                    fill=(245, 235, 150),
                )
        else:
            r = 9
            draw.ellipse(
                [cx - r, cy - r, cx + r, cy + r],
                fill=(255, 110, 65),
                outline=(255, 245, 200),
                width=2,
            )

        tag = f"{actor.label}"
        draw.text((cx - 22, cy + 16), tag, fill=(255, 240, 180), font=font)

    def _draw_hud_overlay(
        self,
        *,
        draw: ImageDraw.ImageDraw,
        telemetry: DroneTelemetry,
        step: ScenarioStep,
        scenario: ScenarioName,
        width: int,
        height: int,
        font: ImageFont.ImageFont,
    ) -> None:
        # Top disclaimer banner
        draw.rectangle([0, 0, width, 24], fill=(150, 35, 30))
        draw.text((8, 6), self.DISCLAIMER_TEXT, fill=(255, 255, 255), font=font)

        # Bottom telemetry bar
        bar_top = height - 42
        draw.rectangle([0, bar_top, width, height], fill=(12, 16, 22))
        lat = telemetry.location.latitude if telemetry.location else 0.0
        lon = telemetry.location.longitude if telemetry.location else 0.0
        line1 = (
            f"FRAME:{telemetry.frame_id} | DRONE:{telemetry.drone_id} | "
            f"ZONE:{telemetry.zone_id} | SCENARIO:{scenario.value}"
        )
        line2 = (
            f"UTC:{telemetry.timestamp.isoformat()} | GPS:({lat:.5f},{lon:.5f}) | "
            f"ALT:{telemetry.altitude_m:.1f}m | SPD:{telemetry.speed_mps:.1f}m/s | "
            f"HDG:{telemetry.heading_deg:.0f}deg"
        )
        draw.text((8, bar_top + 5), line1, fill=(170, 230, 255), font=font)
        draw.text((8, bar_top + 22), line2, fill=(210, 220, 230), font=font)
