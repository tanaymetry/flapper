"""Optional live OpenCV tuner for HSV ranges and flap thresholds."""

from __future__ import annotations

from dataclasses import dataclass

import cv2

from .config import AppConfig


@dataclass
class _Control:
    key: str
    label: str
    minimum: int
    maximum: int
    value: int
    x: int = 0
    y: int = 0
    width: int = 0


class LiveTuner:
    """A compact technical panel that writes tuning values into live config."""

    WINDOW_NAME = "FLAPPER // LIVE TUNER"
    WIDTH = 720
    HEIGHT = 560

    BG = (13, 17, 23)
    PANEL = (22, 27, 34)
    PANEL_ALT = (33, 38, 45)
    BORDER = (48, 54, 61)
    TEXT = (230, 237, 243)
    MUTED = (139, 148, 158)
    GREEN = (80, 185, 63)
    AMBER = (34, 153, 210)

    def __init__(self, config: AppConfig) -> None:
        self.config = config
        b = config.vision.bird_hsv
        p = config.vision.pipe_hsv
        c = config.control

        self._controls = {
            "bird_h_min": _Control("bird_h_min", "H MIN", 0, 179, b.h_min),
            "bird_h_max": _Control("bird_h_max", "H MAX", 0, 179, b.h_max),
            "bird_s_min": _Control("bird_s_min", "S MIN", 0, 255, b.s_min),
            "bird_v_min": _Control("bird_v_min", "V MIN", 0, 255, b.v_min),
            "pipe_h_min": _Control("pipe_h_min", "H MIN", 0, 179, p.h_min),
            "pipe_h_max": _Control("pipe_h_max", "H MAX", 0, 179, p.h_max),
            "pipe_s_min": _Control("pipe_s_min", "S MIN", 0, 255, p.s_min),
            "pipe_v_min": _Control("pipe_v_min", "V MIN", 0, 255, p.v_min),
            "flap_threshold": _Control(
                "flap_threshold",
                "FLAP THRESHOLD",
                0,
                60,
                c.flap_threshold_px,
            ),
            "target_offset": _Control(
                "target_offset",
                "TARGET OFFSET",
                0,
                60,
                c.target_y_offset_px + 30,
            ),
            "cooldown": _Control(
                "cooldown",
                "COOLDOWN MS",
                30,
                400,
                c.flap_cooldown_ms,
            ),
        }
        self._dragging = False

        cv2.namedWindow(self.WINDOW_NAME, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(self.WINDOW_NAME, self.WIDTH, self.HEIGHT)
        cv2.setMouseCallback(self.WINDOW_NAME, self._on_mouse)

    def _on_mouse(self, event: int, x: int, y: int, flags: int, _) -> None:
        if event == cv2.EVENT_LBUTTONDOWN:
            self._dragging = True
            self._set_from_mouse(x, y)
        elif event == cv2.EVENT_MOUSEMOVE and flags & cv2.EVENT_FLAG_LBUTTON:
            if self._dragging:
                self._set_from_mouse(x, y)
        elif event == cv2.EVENT_LBUTTONUP:
            self._dragging = False

    def _set_from_mouse(self, x: int, y: int) -> None:
        for control in self._controls.values():
            if (
                control.x <= x <= control.x + control.width
                and control.y <= y <= control.y + 46
            ):
                track_x = control.x + 12
                track_width = control.width - 24
                ratio = min(1.0, max(0.0, (x - track_x) / track_width))
                control.value = round(
                    control.minimum
                    + ratio * (control.maximum - control.minimum)
                )
                return

    def sync(self) -> None:
        """Read the visual controls into the live config and redraw the panel."""
        b = self.config.vision.bird_hsv
        b.h_min = self._controls["bird_h_min"].value
        b.h_max = max(b.h_min, self._controls["bird_h_max"].value)
        b.s_min = self._controls["bird_s_min"].value
        b.v_min = self._controls["bird_v_min"].value

        p = self.config.vision.pipe_hsv
        p.h_min = self._controls["pipe_h_min"].value
        p.h_max = max(p.h_min, self._controls["pipe_h_max"].value)
        p.s_min = self._controls["pipe_s_min"].value
        p.v_min = self._controls["pipe_v_min"].value

        c = self.config.control
        c.flap_threshold_px = self._controls["flap_threshold"].value
        c.target_y_offset_px = self._controls["target_offset"].value - 30
        c.flap_cooldown_ms = max(
            30,
            self._controls["cooldown"].value,
        )

        self._controls["bird_h_max"].value = b.h_max
        self._controls["pipe_h_max"].value = p.h_max
        self._draw()
        cv2.imshow(self.WINDOW_NAME, self._canvas)
        cv2.waitKey(1)

    def _draw(self) -> None:
        self._canvas = self._blank_canvas()

        cv2.rectangle(
            self._canvas,
            (0, 0),
            (self.WIDTH, 70),
            self.PANEL,
            cv2.FILLED,
        )
        cv2.putText(
            self._canvas,
            "FLAPPER // LIVE TUNER",
            (24, 42),
            cv2.FONT_HERSHEY_DUPLEX,
            0.75,
            self.TEXT,
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            self._canvas,
            "CONFIG SYNC: ACTIVE",
            (510, 42),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            self.GREEN,
            1,
            cv2.LINE_AA,
        )

        self._draw_section(20, 92, 330, "BIRD HSV", self.GREEN)
        self._draw_controls(
            ("bird_h_min", "bird_h_max", "bird_s_min", "bird_v_min"),
            20,
            124,
            330,
        )
        self._draw_section(370, 92, 330, "PIPE HSV", self.AMBER)
        self._draw_controls(
            ("pipe_h_min", "pipe_h_max", "pipe_s_min", "pipe_v_min"),
            370,
            124,
            330,
        )

        self._draw_section(20, 376, 330, "CONTROL", self.GREEN)
        self._draw_controls(
            ("flap_threshold", "target_offset", "cooldown"),
            20,
            408,
            330,
            row_height=50,
        )
        self._draw_live_data(370, 376, 330)

        cv2.putText(
            self._canvas,
            "DRAG SLIDER  |  VALUES WRITE DIRECTLY TO ACTIVE CONFIG",
            (24, 544),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.38,
            self.MUTED,
            1,
            cv2.LINE_AA,
        )

    def _blank_canvas(self):
        import numpy as np

        return np.full(
            (self.HEIGHT, self.WIDTH, 3),
            self.BG,
            dtype=np.uint8,
        )

    def _draw_section(
        self,
        x: int,
        y: int,
        width: int,
        title: str,
        accent: tuple[int, int, int],
    ) -> None:
        cv2.rectangle(
            self._canvas,
            (x, y),
            (x + width, y + 30),
            self.PANEL,
            cv2.FILLED,
        )
        cv2.rectangle(
            self._canvas,
            (x, y),
            (x + 3, y + 30),
            accent,
            cv2.FILLED,
        )
        cv2.putText(
            self._canvas,
            title,
            (x + 14, y + 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            self.TEXT,
            1,
            cv2.LINE_AA,
        )

    def _draw_controls(
        self,
        keys: tuple[str, ...],
        x: int,
        y: int,
        width: int,
        row_height: int = 58,
    ) -> None:
        for index, key in enumerate(keys):
            control = self._controls[key]
            control.x = x
            control.y = y + index * row_height
            control.width = width
            cv2.rectangle(
                self._canvas,
                (control.x, control.y),
                (control.x + control.width, control.y + 46),
                self.PANEL,
                cv2.FILLED,
            )
            cv2.putText(
                self._canvas,
                control.label,
                (control.x + 12, control.y + 16),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.34,
                self.MUTED,
                1,
                cv2.LINE_AA,
            )
            cv2.putText(
                self._canvas,
                str(control.value),
                (control.x + control.width - 52, control.y + 16),
                cv2.FONT_HERSHEY_DUPLEX,
                0.38,
                self.TEXT,
                1,
                cv2.LINE_AA,
            )

            track_x = control.x + 12
            track_y = control.y + 31
            track_width = control.width - 24
            cv2.line(
                self._canvas,
                (track_x, track_y),
                (track_x + track_width, track_y),
                self.BORDER,
                3,
                cv2.LINE_AA,
            )
            ratio = (control.value - control.minimum) / (
                control.maximum - control.minimum
            )
            knob_x = round(track_x + ratio * track_width)
            cv2.circle(
                self._canvas,
                (knob_x, track_y),
                6,
                self.GREEN,
                cv2.FILLED,
                cv2.LINE_AA,
            )

    def _draw_live_data(self, x: int, y: int, width: int) -> None:
        cv2.rectangle(
            self._canvas,
            (x, y),
            (x + width, y + 146),
            self.PANEL,
            cv2.FILLED,
        )
        cv2.putText(
            self._canvas,
            "LIVE CONFIG",
            (x + 14, y + 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            self.TEXT,
            1,
            cv2.LINE_AA,
        )
        rows = (
            ("BIRD HSV", self._range_text("bird")),
            ("PIPE HSV", self._range_text("pipe")),
            ("FLAP", str(self._controls["flap_threshold"].value)),
            ("OFFSET", str(self._controls["target_offset"].value - 30)),
            ("COOLDOWN", f"{self._controls['cooldown'].value} MS"),
        )
        for index, (label, value) in enumerate(rows):
            row_y = y + 50 + index * 18
            cv2.putText(
                self._canvas,
                label,
                (x + 14, row_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.34,
                self.MUTED,
                1,
                cv2.LINE_AA,
            )
            cv2.putText(
                self._canvas,
                value,
                (x + width - 150, row_y),
                cv2.FONT_HERSHEY_DUPLEX,
                0.34,
                self.TEXT,
                1,
                cv2.LINE_AA,
            )

    def _range_text(self, prefix: str) -> str:
        h_min = self._controls[f"{prefix}_h_min"].value
        h_max = self._controls[f"{prefix}_h_max"].value
        s_min = self._controls[f"{prefix}_s_min"].value
        v_min = self._controls[f"{prefix}_v_min"].value
        return f"H {h_min}-{h_max}  S {s_min}  V {v_min}"
