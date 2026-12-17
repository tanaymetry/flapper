"""Configuration and tunable parameters for Flapper."""

from dataclasses import dataclass, field
from typing import Tuple


@dataclass
class HSVRange:
    """OpenCV HSV color range (H: 0-179, S: 0-255, V: 0-255)."""

    h_min: int
    s_min: int
    v_min: int
    h_max: int
    s_max: int
    v_max: int

    @property
    def lower(self) -> Tuple[int, int, int]:
        return (self.h_min, self.s_min, self.v_min)

    @property
    def upper(self) -> Tuple[int, int, int]:
        return (self.h_max, self.s_max, self.v_max)


@dataclass
class VisionConfig:
    """Computer-vision detection settings (easily tunable)."""

    # Yellow bird HSV range (OpenCV H is 0..179; cap H at 32 to exclude green pipe highlights)
    bird_hsv: HSVRange = field(
        default_factory=lambda: HSVRange(
            h_min=18, s_min=110, v_min=130,
            h_max=32, s_max=255, v_max=255,
        )
    )

    # Green pipe HSV range
    pipe_hsv: HSVRange = field(
        default_factory=lambda: HSVRange(
            h_min=36, s_min=70, v_min=60,
            h_max=85, s_max=255, v_max=255,
        )
    )

    # Region of interest: ignore bottom ground strip (grass/dirt) and tiny top border
    ground_ratio: float = 0.80
    ceiling_ratio: float = 0.01

    # Horizontal search band for the bird (fraction of canvas width)
    bird_x_min_ratio: float = 0.05
    bird_x_max_ratio: float = 0.52
    min_bird_area: int = 50

    # Pipe column & gap geometry filters (pixels, scaled if canvas differs)
    min_pipe_width: int = 16
    max_pipe_width: int = 150
    min_pipe_col_pixels: int = 12
    min_gap_height: int = 50
    pipe_pass_margin_px: int = 6

    # Morphological cleanup kernel size
    morph_kernel_size: int = 3


@dataclass
class ControlConfig:
    """Flap decision & game-loop timing settings (easily tunable)."""

    # Press Space when predicted_y > target_y + flap_threshold_px
    # (Remember: larger Y is lower on screen)
    flap_threshold_px: int = 0

    # Aim 68% down the pipe gap (lower-middle safe zone) so upward flap arcs never clip the top pipe
    gap_target_ratio: float = 0.68
    target_y_offset_px: int = 0

    # Minimum clearance (px) between top of bird and top pipe bottom edge
    headroom_margin_px: int = 40

    # Velocity lookahead (PD control): predicted_y = bird_y + vy * lookahead_s
    velocity_lookahead_s: float = 0.085

    # Suppress extra flaps if bird is already rising faster than this (px/s, negative = up)
    max_rise_speed_px_s: float = -140.0

    # Minimum milliseconds between consecutive Space presses (normal vs steep climb)
    flap_cooldown_ms: int = 130
    climb_cooldown_ms: int = 80
    climb_distance_px: int = 45

    # Idle cruise altitude (fraction of canvas height) before first pipes appear
    idle_cruise_ratio: float = 0.48
    idle_flap_threshold_px: int = 6

    # Game-over detection & restart behavior
    stationary_timeout_s: float = 1.25
    stationary_tolerance_px: float = 2.0
    missing_bird_timeout_s: float = 1.0
    post_start_grace_s: float = 0.6
    post_restart_delay_s: float = 0.55

    # Relative (x, y) fallback click points on the canvas for "Play Again" / "OK"
    play_again_click_ratios: Tuple[Tuple[float, float], ...] = (
        (0.36, 0.73),
        (0.50, 0.72),
    )


@dataclass
class BrowserConfig:
    """Playwright browser & capture settings."""

    url: str = "https://flappybird.io/"
    headless: bool = False
    viewport_width: int = 960
    viewport_height: int = 760
    canvas_selector: str = "canvas"
    use_mss_capture: bool = True
    use_cdp_screenshot: bool = True
    jpeg_quality: int = 85
    page_load_timeout_ms: int = 30000


@dataclass
class AppConfig:
    """Top-level configuration container."""

    vision: VisionConfig = field(default_factory=VisionConfig)
    control: ControlConfig = field(default_factory=ControlConfig)
    browser: BrowserConfig = field(default_factory=BrowserConfig)
    show_debug_window: bool = True
    enable_trackbars: bool = False
    target_fps: int = 60
