"""OpenCV + NumPy computer vision for detecting the bird, pipes, and next gap."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2
import numpy as np

from .config import VisionConfig


@dataclass
class BirdDetection:
    """Detected yellow bird in full-frame pixel coordinates."""

    x: int
    y: int
    width: int
    height: int
    area: float


@dataclass
class PipeGap:
    """Detected green pipe pair and its vertical gap in full-frame coordinates."""

    x_start: int
    x_end: int
    gap_top: int
    gap_bottom: int
    gap_center_y: int

    @property
    def center_x(self) -> int:
        return (self.x_start + self.x_end) // 2

    @property
    def width(self) -> int:
        return self.x_end - self.x_start + 1

    @property
    def gap_height(self) -> int:
        return self.gap_bottom - self.gap_top


@dataclass
class VisionResult:
    """Per-frame detection output."""

    bird: Optional[BirdDetection]
    pipes: List[PipeGap]
    next_pipe: Optional[PipeGap]
    play_again_btn: Optional[Tuple[int, int]]
    tap_prompt: bool
    y_top: int
    y_ground: int
    frame_width: int
    frame_height: int


def _contiguous_true_runs(mask_1d: np.ndarray) -> List[Tuple[int, int]]:
    """Return inclusive (start, end) index pairs for contiguous True runs."""
    if mask_1d.size == 0:
        return []
    padded = np.concatenate(([False], mask_1d, [False]))
    diffs = np.diff(padded.astype(np.int8))
    starts = np.where(diffs == 1)[0]
    ends = np.where(diffs == -1)[0] - 1
    return list(zip(starts.tolist(), ends.tolist()))


class VisionAnalyzer:
    """Detects the bird and green pipe gaps from a BGR canvas screenshot."""

    def __init__(self, config: VisionConfig) -> None:
        self.config = config
        k = max(1, config.morph_kernel_size)
        self._kernel = np.ones((k, k), dtype=np.uint8)

    def analyze(self, frame_bgr: np.ndarray) -> VisionResult:
        """Run bird and pipe-gap detection on a BGR frame."""
        h, w = frame_bgr.shape[:2]
        y_top = max(0, int(h * self.config.ceiling_ratio))
        y_ground = min(h, int(h * self.config.ground_ratio))

        hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
        hsv_roi = hsv[y_top:y_ground, :]

        bird = self._detect_bird(hsv_roi, w, y_top)
        play_again_btn = self._detect_play_again_button(hsv, w, h)
        tap_prompt = (
            self._detect_tap_prompt(hsv, w, h)
            if play_again_btn is None
            else False
        )
        pipes = self._detect_pipes(hsv_roi, y_top) if play_again_btn is None else []
        next_pipe = self._select_next_pipe(pipes, bird)

        return VisionResult(
            bird=bird,
            pipes=pipes,
            next_pipe=next_pipe,
            play_again_btn=play_again_btn,
            tap_prompt=tap_prompt,
            y_top=y_top,
            y_ground=y_ground,
            frame_width=w,
            frame_height=h,
        )

    def _detect_tap_prompt(self, hsv: np.ndarray, frame_w: int, frame_h: int) -> bool:
        """Detect the red 'TAP' badge on the Get Ready screen."""
        y1 = int(frame_h * 0.30)
        y2 = int(frame_h * 0.78)
        x1 = int(frame_w * 0.35)
        x2 = int(frame_w * 0.80)
        if y2 <= y1 or x2 <= x1:
            return False

        roi = hsv[y1:y2, x1:x2]
        red_low = cv2.inRange(roi, (0, 140, 140), (10, 255, 255))
        red_high = cv2.inRange(roi, (170, 140, 140), (179, 255, 255))
        red_mask = cv2.bitwise_or(red_low, red_high)
        white_mask = cv2.inRange(roi, (0, 0, 200), (179, 50, 255))

        closed = cv2.morphologyEx(
            red_mask, cv2.MORPH_CLOSE, np.ones((5, 5), dtype=np.uint8)
        )
        contours, _ = cv2.findContours(
            closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        for c in contours:
            bx, by, bw, bh = cv2.boundingRect(c)
            if bw < 45 or bh < 18:
                continue
            aspect = bw / float(bh)
            if not (1.5 <= aspect <= 4.5):
                continue
            box_area = float(bw * bh)
            red_px = int(np.count_nonzero(red_mask[by : by + bh, bx : bx + bw]))
            white_px = int(np.count_nonzero(white_mask[by : by + bh, bx : bx + bw]))
            if red_px / box_area >= 0.35 and white_px / box_area >= 0.06:
                return True
        return False

    def _detect_play_again_button(
        self, hsv: np.ndarray, frame_w: int, frame_h: int
    ) -> Optional[Tuple[int, int]]:
        """Detect the bright green 'PLAY AGAIN' button inside the game-over panel."""
        y1 = int(frame_h * 0.52)
        y2 = int(frame_h * 0.88)
        x1 = int(frame_w * 0.15)
        x2 = int(frame_w * 0.85)
        if y2 <= y1 or x2 <= x1:
            return None

        roi = hsv[y1:y2, x1:x2]
        green_mask = cv2.inRange(roi, (35, 110, 110), (80, 255, 255))
        white_mask = cv2.inRange(roi, (0, 0, 195), (179, 60, 255))

        # Close across the white text so the button forms a solid rectangle
        btn_kernel = np.ones((7, 7), dtype=np.uint8)
        closed = cv2.morphologyEx(green_mask, cv2.MORPH_CLOSE, btn_kernel)
        contours, _ = cv2.findContours(
            closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        best_center: Optional[Tuple[int, int]] = None
        best_area = 0.0
        for c in contours:
            bx, by, bw, bh = cv2.boundingRect(c)
            if bw < 70 or bh < 20:
                continue
            aspect = bw / float(bh)
            if not (1.8 <= aspect <= 5.5):
                continue

            box_area = float(bw * bh)
            green_px = int(np.count_nonzero(green_mask[by : by + bh, bx : bx + bw]))
            white_px = int(np.count_nonzero(white_mask[by : by + bh, bx : bx + bw]))
            if green_px / box_area < 0.35 or white_px / box_area < 0.07:
                continue

            if box_area > best_area:
                best_area = box_area
                best_center = (x1 + bx + bw // 2, y1 + by + bh // 2)

        return best_center

    def _detect_bird(
        self, hsv_roi: np.ndarray, frame_w: int, y_top: int
    ) -> Optional[BirdDetection]:
        x_min = max(0, int(frame_w * self.config.bird_x_min_ratio))
        x_max = min(frame_w, int(frame_w * self.config.bird_x_max_ratio))
        if x_max <= x_min:
            return None

        bird_roi = hsv_roi[:, x_min:x_max]
        mask = cv2.inRange(
            bird_roi,
            self.config.bird_hsv.lower,
            self.config.bird_hsv.upper,
        )
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self._kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self._kernel)

        contours, _ = cv2.findContours(
            mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        if not contours:
            return None

        largest = max(contours, key=cv2.contourArea)
        area = float(cv2.contourArea(largest))
        if area < self.config.min_bird_area:
            return None

        bx, by, bw, bh = cv2.boundingRect(largest)
        moments = cv2.moments(largest)
        if moments["m00"] > 0:
            cx = int(moments["m10"] / moments["m00"]) + x_min
            cy = int(moments["m01"] / moments["m00"]) + y_top
        else:
            cx = bx + bw // 2 + x_min
            cy = by + bh // 2 + y_top

        return BirdDetection(x=cx, y=cy, width=bw, height=bh, area=area)

    def _detect_pipes(self, hsv_roi: np.ndarray, y_top: int) -> List[PipeGap]:
        mask = cv2.inRange(
            hsv_roi,
            self.config.pipe_hsv.lower,
            self.config.pipe_hsv.upper,
        )
        # Close small interior gaps caused by specular highlights on the pipe
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self._kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self._kernel)

        col_counts = np.count_nonzero(mask, axis=0)
        is_pipe_col = col_counts >= self.config.min_pipe_col_pixels
        x_runs = _contiguous_true_runs(is_pipe_col)

        pipes: List[PipeGap] = []
        roi_h = mask.shape[0]

        for x_start, x_end in x_runs:
            width = x_end - x_start + 1
            if width < self.config.min_pipe_width or width > self.config.max_pipe_width:
                continue

            band = mask[:, x_start : x_end + 1]
            row_threshold = max(2, int(width * 0.25))
            row_has_pipe = np.count_nonzero(band, axis=1) >= row_threshold

            # Require substantial vertical green presence to reject small scenery artifacts
            if int(np.count_nonzero(row_has_pipe)) < self.config.min_pipe_col_pixels:
                continue

            non_pipe_runs = _contiguous_true_runs(~row_has_pipe)
            if not non_pipe_runs:
                continue

            # Largest contiguous vertical non-green region in this pipe band is the gap
            best_gap = max(non_pipe_runs, key=lambda r: r[1] - r[0])
            gap_top_roi, gap_bottom_roi = best_gap
            gap_height = gap_bottom_roi - gap_top_roi + 1
            if gap_height < self.config.min_gap_height:
                continue

            # Guard against false detections where the "gap" spans almost the entire screen
            if gap_height >= roi_h - 5:
                continue

            gap_top = gap_top_roi + y_top
            gap_bottom = gap_bottom_roi + y_top
            gap_center_y = (gap_top + gap_bottom) // 2

            pipes.append(
                PipeGap(
                    x_start=x_start,
                    x_end=x_end,
                    gap_top=gap_top,
                    gap_bottom=gap_bottom,
                    gap_center_y=gap_center_y,
                )
            )

        pipes.sort(key=lambda p: p.x_start)
        return pipes

    def _select_next_pipe(
        self, pipes: List[PipeGap], bird: Optional[BirdDetection]
    ) -> Optional[PipeGap]:
        if not pipes:
            return None
        if bird is None:
            return pipes[0]

        cutoff_x = bird.x - self.config.pipe_pass_margin_px
        for pipe in pipes:
            if pipe.x_end >= cutoff_x:
                return pipe
        return None


def draw_debug_overlay(
    frame_bgr: np.ndarray,
    result: VisionResult,
    target_y: Optional[int],
    flap_threshold_px: int,
    state_name: str,
    fps: float,
    runs: int,
) -> np.ndarray:
    """Return a copy of the frame annotated with detections and control targets."""
    vis = frame_bgr.copy()
    w = result.frame_width

    # Ground cutoff line
    cv2.line(vis, (0, result.y_ground), (w, result.y_ground), (120, 120, 120), 1)

    # All detected pipes
    for pipe in result.pipes:
        is_next = result.next_pipe is not None and pipe.x_start == result.next_pipe.x_start
        color = (0, 255, 0) if is_next else (0, 140, 0)
        thickness = 2 if is_next else 1

        cv2.rectangle(
            vis,
            (pipe.x_start, result.y_top),
            (pipe.x_end, result.y_ground),
            color,
            thickness,
        )
        cv2.line(
            vis,
            (pipe.x_start, pipe.gap_top),
            (pipe.x_end, pipe.gap_top),
            (255, 255, 0),
            thickness,
        )
        cv2.line(
            vis,
            (pipe.x_start, pipe.gap_bottom),
            (pipe.x_end, pipe.gap_bottom),
            (255, 255, 0),
            thickness,
        )
        if is_next:
            cv2.circle(vis, (pipe.center_x, pipe.gap_center_y), 6, (0, 0, 255), -1)

    # Target Y and flap threshold line
    if target_y is not None:
        cv2.line(vis, (0, target_y), (w, target_y), (255, 0, 255), 1)
        thresh_y = target_y + flap_threshold_px
        cv2.line(vis, (0, thresh_y), (w, thresh_y), (0, 165, 255), 1)

    # Bird detection
    if result.bird is not None:
        b = result.bird
        half_w = max(8, b.width // 2)
        half_h = max(8, b.height // 2)
        cv2.rectangle(
            vis,
            (b.x - half_w, b.y - half_h),
            (b.x + half_w, b.y + half_h),
            (0, 255, 255),
            2,
        )
        cv2.circle(vis, (b.x, b.y), 4, (0, 0, 255), -1)

    # Play Again button detection
    if result.play_again_btn is not None:
        px, py = result.play_again_btn
        cv2.circle(vis, (px, py), 10, (255, 100, 0), 2)
        cv2.putText(
            vis,
            "PLAY AGAIN",
            (px - 45, py - 14),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 100, 0),
            2,
            cv2.LINE_AA,
        )

    # HUD
    bird_y_str = str(result.bird.y) if result.bird else "None"
    target_str = str(target_y) if target_y is not None else "None"
    hud = f"State: {state_name} | FPS: {fps:.1f} | Run: {runs} | BirdY: {bird_y_str} | TargetY: {target_str}"
    cv2.rectangle(vis, (0, 0), (w, 26), (20, 20, 20), -1)
    cv2.putText(
        vis,
        hud,
        (8, 18),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    return vis
