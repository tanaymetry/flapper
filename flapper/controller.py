"""Game state machine and velocity-aware (PD) flap decision controller."""

from __future__ import annotations

import time
from enum import Enum, auto
from typing import Optional

from .browser import GameBrowser
from .config import ControlConfig
from .vision import VisionResult


class GameState(Enum):
    READY = auto()
    PLAYING = auto()
    GAME_OVER = auto()


class FlappyController:
    """Decides when to press Space and manages start / restart transitions."""

    def __init__(self, config: ControlConfig) -> None:
        self.config = config
        self.state: GameState = GameState.READY
        self.runs: int = 0

        self._last_flap_time: float = 0.0
        self._play_start_time: float = 0.0
        self._last_bird_y: Optional[int] = None
        self._last_bird_time: Optional[float] = None
        self._vy: float = 0.0
        self._last_bird_move_time: float = 0.0
        self._last_bird_seen_time: float = 0.0

        self._restart_clicked: bool = False
        self._restart_click_time: float = 0.0
        self._button_gone_time: Optional[float] = None
        self._last_tap_retry_time: float = 0.0

    def step(
        self,
        browser: GameBrowser,
        vision: VisionResult,
        now: Optional[float] = None,
    ) -> Optional[int]:
        """Advance the controller by one frame and return the active target_y (if any)."""
        if now is None:
            now = time.monotonic()

        if self.state == GameState.READY:
            self._handle_ready(browser, now)
            return None

        if self.state == GameState.PLAYING:
            return self._handle_playing(browser, vision, now)

        if self.state == GameState.GAME_OVER:
            self._handle_game_over(browser, vision, now)
            return None

        return None

    def _handle_ready(self, browser: GameBrowser, now: float) -> None:
        # Focus canvas and press Space to start the game on flappybird.io
        browser.focus_canvas()
        browser.press_space()
        self.runs += 1
        self.state = GameState.PLAYING
        self._play_start_time = now
        self._last_flap_time = now
        self._last_bird_y = None
        self._last_bird_time = None
        self._vy = 0.0
        self._last_bird_move_time = now
        self._last_bird_seen_time = now

    def _handle_playing(
        self, browser: GameBrowser, vision: VisionResult, now: float
    ) -> Optional[int]:
        # Consciously detect Game Over as soon as the PLAY AGAIN button appears
        if (
            vision.play_again_btn is not None
            and (now - self._play_start_time) >= self.config.post_start_grace_s
        ):
            self._enter_game_over()
            return None

        # If the red TAP prompt is still on screen, tap/press Space to start the run
        if vision.tap_prompt:
            if (now - self._last_tap_retry_time) >= 0.4:
                browser.focus_canvas()
                browser.press_space()
                self._last_tap_retry_time = now
                self._play_start_time = now
                self._last_bird_move_time = now
                self._last_bird_seen_time = now
            return None

        bird = vision.bird

        # Update velocity (px/s) and movement tracking
        if bird is not None:
            self._last_bird_seen_time = now
            if self._last_bird_y is not None and self._last_bird_time is not None:
                dt = now - self._last_bird_time
                if dt > 0.002:
                    inst_vy = (bird.y - self._last_bird_y) / dt
                    self._vy = 0.55 * inst_vy + 0.45 * self._vy
            if (
                self._last_bird_y is None
                or abs(bird.y - self._last_bird_y) > self.config.stationary_tolerance_px
            ):
                self._last_bird_move_time = now
            self._last_bird_y = bird.y
            self._last_bird_time = now

        # Fallback Game Over check if button wasn't detected
        if (now - self._play_start_time) >= self.config.post_start_grace_s:
            bird_missing = (
                now - self._last_bird_seen_time
            ) >= self.config.missing_bird_timeout_s
            bird_stuck = (
                now - self._last_bird_move_time
            ) >= self.config.stationary_timeout_s
            if bird_missing or bird_stuck:
                self._enter_game_over()
                return None

        # Choose target Y: lower-middle safe zone of the next pipe gap, or idle cruise
        if vision.next_pipe is not None:
            pipe = vision.next_pipe
            raw_target = (
                pipe.gap_top
                + int(pipe.gap_height * self.config.gap_target_ratio)
                + self.config.target_y_offset_px
            )
            min_safe = pipe.gap_top + 50
            max_safe = pipe.gap_bottom - 26
            if min_safe <= max_safe:
                target_y = max(min_safe, min(max_safe, raw_target))
            else:
                target_y = pipe.gap_center_y
            threshold = self.config.flap_threshold_px
        else:
            target_y = int(vision.frame_height * self.config.idle_cruise_ratio)
            threshold = self.config.idle_flap_threshold_px

        # Velocity-aware (PD) flap decision with headroom guard & steep-climb mode
        if bird is not None:
            bird_top_y = bird.y - max(10, bird.height // 2)
            near_top_pipe = (
                vision.next_pipe is not None
                and bird_top_y <= (vision.next_pipe.gap_top + self.config.headroom_margin_px)
            )
            if not near_top_pipe:
                far_below = bird.y > (target_y + self.config.climb_distance_px)
                if far_below:
                    # Steep upward pipe shift: rapid multi-flaps to climb quickly
                    cooldown_s = self.config.climb_cooldown_ms / 1000.0
                    if (now - self._last_flap_time) >= cooldown_s:
                        browser.press_space()
                        self._last_flap_time = now
                else:
                    predicted_y = bird.y + self._vy * self.config.velocity_lookahead_s
                    already_rising_fast = (
                        self._vy < self.config.max_rise_speed_px_s
                        and bird.y <= target_y + 15
                    )
                    if not already_rising_fast and predicted_y > (target_y + threshold):
                        cooldown_s = self.config.flap_cooldown_ms / 1000.0
                        if (now - self._last_flap_time) >= cooldown_s:
                            browser.press_space()
                            self._last_flap_time = now

        return target_y

    def _enter_game_over(self) -> None:
        self.state = GameState.GAME_OVER
        self._restart_clicked = False
        self._restart_click_time = 0.0
        self._button_gone_time = None

    def _handle_game_over(
        self, browser: GameBrowser, vision: VisionResult, now: float
    ) -> None:
        # Step 1: Click Play Again (using detected button coordinates if visible)
        if not self._restart_clicked or (
            vision.play_again_btn is not None
            and (now - self._restart_click_time) >= 0.8
        ):
            browser.try_click_play_again(
                self.config.play_again_click_ratios,
                detected_button_px=vision.play_again_btn,
            )
            self._restart_clicked = True
            self._restart_click_time = now
            self._button_gone_time = None
            return

        # Step 2: Wait until Play Again button disappears (confirming Get Ready screen)
        if vision.play_again_btn is None:
            if self._button_gone_time is None:
                self._button_gone_time = now
            elif (now - self._button_gone_time) >= self.config.post_restart_delay_s:
                self.state = GameState.READY
