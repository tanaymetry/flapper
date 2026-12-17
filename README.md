# Flapper

A computer-vision Flappy Bird bot that plays [https://flappybird.io/](https://flappybird.io/) in a real non-headless Chromium browser using **Playwright**, **OpenCV**, and **NumPy**.

## Features
- **Non-headless Playwright browser** with fast CDP canvas screenshot capture (`Page.captureScreenshot` clipped to `<canvas>`).
- **HSV Bird & Pipe Detection** (OpenCV + NumPy): detects the yellow bird and green pipe pairs, excludes the ground grass strip, and finds the vertical center of the next upcoming gap.
- **Full Game Loop State Machine**:
  - Presses `Space` once to start from the ready screen.
  - Maintains a safe idle cruise altitude during the initial seconds before pipes appear.
  - Flaps when `bird_y > target_y + flap_threshold_px` with a tunable cooldown—supporting both multiple consecutive jumps and idle-then-flap drops.
  - Detects Game Over (missing or stationary bird) and clicks **Play Again** to automatically restart.
- **Live Debug Overlay & Technical Live Tuner** (`--tune`) for adjusting HSV ranges and flap thresholds in real time.

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
playwright install chromium
```

## Run

```powershell
python -m flapper.main
```

For a technical desktop control panel:

```powershell
python -m flapper.gui
```

Optional flags:
- `--tune` — open the technical live tuner for HSV ranges, flap threshold, target offset, and cooldown.
- `--no-debug` — disable the OpenCV debug overlay window.
- `--threshold 8` — override `flap_threshold_px`.
- `--cooldown 120` — override `flap_cooldown_ms`.
- `--fps 60` — target loop FPS cap.

All defaults live in `flapper/config.py`.
