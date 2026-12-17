"""Entry point and high-FPS game loop for Flapper."""

from __future__ import annotations

import argparse
import time

import cv2

from .browser import GameBrowser
from .calibrator import LiveTuner
from .config import AppConfig
from .controller import FlappyController
from .vision import VisionAnalyzer, draw_debug_overlay


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Play https://flappybird.io/ using Playwright + OpenCV + NumPy."
    )
    parser.add_argument(
        "--no-debug",
        action="store_true",
        help="Disable the OpenCV debug overlay window.",
    )
    parser.add_argument(
        "--tune",
        action="store_true",
        help="Open live OpenCV trackbars to tune HSV ranges and flap thresholds.",
    )
    parser.add_argument(
        "--threshold",
        type=int,
        default=None,
        help="Override flap_threshold_px (default: 8).",
    )
    parser.add_argument(
        "--cooldown",
        type=int,
        default=None,
        help="Override flap_cooldown_ms (default: 120).",
    )
    parser.add_argument(
        "--fps",
        type=int,
        default=60,
        help="Target loop FPS cap (default: 60).",
    )
    return parser.parse_args()


def run(config: AppConfig) -> None:
    """Launch the non-headless browser and run the continuous CV control loop."""
    analyzer = VisionAnalyzer(config.vision)
    controller = FlappyController(config.control)
    tuner = LiveTuner(config) if config.enable_trackbars else None

    min_frame_dt = 1.0 / max(1, config.target_fps)
    fps_ema = 0.0
    prev_time = time.perf_counter()
    debug_window_ready = False

    with GameBrowser(config.browser) as browser:
        print("Flapper started on", config.browser.url)
        print("Press 'q' in the debug window or Ctrl+C in the terminal to stop.")

        try:
            while True:
                loop_start = time.perf_counter()

                if tuner is not None:
                    tuner.sync()

                frame = browser.capture_frame()
                vision = analyzer.analyze(frame)
                target_y = controller.step(browser, vision)

                now = time.perf_counter()
                dt = max(1e-6, now - prev_time)
                prev_time = now
                inst_fps = 1.0 / dt
                fps_ema = inst_fps if fps_ema == 0.0 else (0.9 * fps_ema + 0.1 * inst_fps)

                if config.show_debug_window:
                    overlay = draw_debug_overlay(
                        frame_bgr=frame,
                        result=vision,
                        target_y=target_y,
                        flap_threshold_px=config.control.flap_threshold_px,
                        state_name=controller.state.name,
                        fps=fps_ema,
                        runs=controller.runs,
                    )
                    if not debug_window_ready:
                        cv2.namedWindow("Flapper Vision", cv2.WINDOW_NORMAL)
                        cv2.resizeWindow("Flapper Vision", 560, 440)
                        cv2.moveWindow(
                            "Flapper Vision",
                            config.browser.viewport_width + 20,
                            20,
                        )
                        debug_window_ready = True
                    cv2.imshow("Flapper Vision", overlay)
                    key = cv2.waitKey(1) & 0xFF
                    if key in (ord("q"), 27):
                        break

                elapsed = time.perf_counter() - loop_start
                if elapsed < min_frame_dt:
                    time.sleep(min_frame_dt - elapsed)
        except KeyboardInterrupt:
            print("\nStopping Flapper...")
        finally:
            if config.show_debug_window or tuner is not None:
                cv2.destroyAllWindows()


def main() -> None:
    args = parse_args()
    config = AppConfig()
    config.show_debug_window = not args.no_debug
    config.enable_trackbars = args.tune
    config.target_fps = args.fps

    if args.threshold is not None:
        config.control.flap_threshold_px = args.threshold
    if args.cooldown is not None:
        config.control.flap_cooldown_ms = args.cooldown

    run(config)


if __name__ == "__main__":
    main()
