"""Playwright browser automation and high-FPS canvas capture."""

from __future__ import annotations

import base64
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import cv2
import numpy as np
from playwright.sync_api import (
    Browser,
    BrowserContext,
    CDPSession,
    Locator,
    Page,
    Playwright,
    Route,
    sync_playwright,
)

try:
    import mss
except ImportError:
    mss = None

from .config import BrowserConfig


_AD_HOST_FRAGMENTS = (
    "doubleclick.net",
    "googlesyndication.com",
    "googleadservices.com",
    "adservice.google.",
    "googletagmanager.com",
    "google-analytics.com",
    "adnxs.com",
    "adsafeprotected.com",
    "criteo.com",
    "pubmatic.com",
    "rubiconproject.com",
    "openx.net",
    "taboola.com",
    "outbrain.com",
    "amazon-adsystem.com",
    "moatads.com",
    "scorecardresearch.com",
)


@dataclass
class CanvasBox:
    """Bounding box of the game canvas in CSS pixels."""

    x: float
    y: float
    width: float
    height: float


class GameBrowser:
    """Manages a non-headless Chromium session on flappybird.io."""

    def __init__(self, config: BrowserConfig) -> None:
        self.config = config
        self._pw: Optional[Playwright] = None
        self._browser: Optional[Browser] = None
        self._context: Optional[BrowserContext] = None
        self._page: Optional[Page] = None
        self._cdp: Optional[CDPSession] = None
        self._canvas: Optional[Locator] = None
        self._canvas_box: Optional[CanvasBox] = None
        self._mss = mss.mss() if (mss is not None and config.use_mss_capture) else None
        self._mss_region: Optional[Dict[str, int]] = None
        self._frame_count: int = 0

    def __enter__(self) -> "GameBrowser":
        self.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    def start(self) -> None:
        """Launch Chromium, open flappybird.io, and locate the game canvas."""
        self._pw = sync_playwright().start()
        self._browser = self._pw.chromium.launch(
            headless=self.config.headless,
            args=[
                "--window-position=0,0",
                "--disable-background-timer-throttling",
                "--disable-renderer-backgrounding",
                "--disable-backgrounding-occluded-windows",
            ],
        )
        self._context = self._browser.new_context(
            viewport={
                "width": self.config.viewport_width,
                "height": self.config.viewport_height,
            },
            device_scale_factor=1,
        )
        self._context.add_init_script("window.open = () => null;")
        self._context.route("**/*", self._route_filter)
        self._page = self._context.new_page()
        self._context.on("page", self._on_extra_page)
        self._page.goto(
            self.config.url,
            wait_until="domcontentloaded",
            timeout=self.config.page_load_timeout_ms,
        )

        # Wait for the game canvas to appear and have a valid size
        self._canvas = self._page.locator(self.config.canvas_selector).first
        self._canvas.wait_for(state="visible", timeout=self.config.page_load_timeout_ms)
        self._cleanup_page_ads()
        self.refresh_canvas_box()

        # Center the canvas in view and focus it for keyboard events
        self._canvas.scroll_into_view_if_needed()
        self.refresh_canvas_box()
        self.focus_canvas()

        if self._mss is not None:
            self.refresh_mss_region()

        if self.config.use_cdp_screenshot:
            try:
                self._cdp = self._context.new_cdp_session(self._page)
            except Exception:
                self._cdp = None

    def refresh_mss_region(self) -> Optional[Dict[str, int]]:
        """Compute screen-space bounding box of the canvas for fast mss capture."""
        if self._page is None or self._canvas_box is None:
            return None
        try:
            win = self._page.evaluate(
                """() => ({
                    sx: window.screenX,
                    sy: window.screenY,
                    ow: window.outerWidth,
                    oh: window.outerHeight,
                    iw: window.innerWidth,
                    ih: window.innerHeight,
                    dpr: window.devicePixelRatio || 1
                })"""
            )
            border_x = max(0.0, (win["ow"] - win["iw"]) / 2.0)
            chrome_top = max(0.0, win["oh"] - win["ih"] - border_x)
            dpr = win["dpr"]
            self._mss_region = {
                "left": int(round((win["sx"] + border_x + self._canvas_box.x) * dpr)),
                "top": int(round((win["sy"] + chrome_top + self._canvas_box.y) * dpr)),
                "width": max(1, int(round(self._canvas_box.width * dpr))),
                "height": max(1, int(round(self._canvas_box.height * dpr))),
            }
        except Exception:
            self._mss_region = None
        return self._mss_region

    def _route_filter(self, route: Route) -> None:
        """Abort requests to known ad/tracker domains."""
        url = route.request.url.lower()
        if any(frag in url for frag in _AD_HOST_FRAGMENTS):
            try:
                route.abort()
                return
            except Exception:
                pass
        try:
            route.continue_()
        except Exception:
            pass

    def _cleanup_page_ads(self) -> None:
        """Remove ad iframes/banners from the DOM so they cannot intercept clicks."""
        if self._page is None:
            return
        try:
            self._page.evaluate(
                """() => {
                    const selectors = [
                        'ins.adsbygoogle',
                        'iframe[src*="ad"]',
                        'iframe[id*="google_ads"]',
                        '[id*="google_ads"]',
                        '[class*="ad-banner"]',
                        '[class*="adsbygoogle"]'
                    ];
                    for (const sel of selectors) {
                        document.querySelectorAll(sel).forEach(el => el.remove());
                    }
                }"""
            )
        except Exception:
            pass

    def _on_extra_page(self, extra_page: Page) -> None:
        """Close any popup/ad tab opened by the site and keep the game focused."""
        if extra_page != self._page:
            try:
                extra_page.close()
            except Exception:
                pass
            if self._page is not None:
                try:
                    self._page.bring_to_front()
                except Exception:
                    pass

    def refresh_canvas_box(self) -> CanvasBox:
        """Update and return the current bounding box of the canvas."""
        if self._canvas is None:
            raise RuntimeError("Canvas locator is not initialized.")
        box = self._canvas.bounding_box()
        if not box or box["width"] <= 0 or box["height"] <= 0:
            raise RuntimeError("Could not obtain a valid canvas bounding box.")
        self._canvas_box = CanvasBox(
            x=box["x"],
            y=box["y"],
            width=box["width"],
            height=box["height"],
        )
        return self._canvas_box

    @property
    def canvas_box(self) -> CanvasBox:
        if self._canvas_box is None:
            return self.refresh_canvas_box()
        return self._canvas_box

    def focus_canvas(self) -> None:
        """Click near the top-center of the canvas to ensure keyboard focus."""
        if self._page is None:
            return
        box = self.canvas_box
        self._page.mouse.click(box.x + box.width * 0.5, box.y + box.height * 0.2)

    def capture_frame(self) -> np.ndarray:
        """Capture the game canvas as a BGR OpenCV image (NumPy ndarray)."""
        self._frame_count += 1
        if self._mss is not None and self._mss_region is not None:
            # Refresh region every 120 frames in case user moved the browser window
            if self._frame_count % 120 == 0:
                self.refresh_mss_region()
            try:
                shot = self._mss.grab(self._mss_region)
                frame = cv2.cvtColor(np.asarray(shot), cv2.COLOR_BGRA2BGR)
                if (
                    self._canvas_box is not None
                    and (
                        frame.shape[1] != int(round(self._canvas_box.width))
                        or frame.shape[0] != int(round(self._canvas_box.height))
                    )
                ):
                    frame = cv2.resize(
                        frame,
                        (int(round(self._canvas_box.width)), int(round(self._canvas_box.height))),
                        interpolation=cv2.INTER_LINEAR,
                    )
                return frame
            except Exception:
                pass

        if self._cdp is not None and self._canvas_box is not None:
            try:
                result = self._cdp.send(
                    "Page.captureScreenshot",
                    {
                        "format": "jpeg",
                        "quality": self.config.jpeg_quality,
                        "fromSurface": True,
                        "clip": {
                            "x": self._canvas_box.x,
                            "y": self._canvas_box.y,
                            "width": self._canvas_box.width,
                            "height": self._canvas_box.height,
                            "scale": 1,
                        },
                    },
                )
                raw = base64.b64decode(result["data"])
                img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
                if img is not None:
                    return img
            except Exception:
                # Fall back to standard Playwright screenshot if CDP clip fails
                self._cdp = None

        if self._canvas is None:
            raise RuntimeError("Browser not started.")
        raw = self._canvas.screenshot(type="jpeg", quality=self.config.jpeg_quality)
        img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            raise RuntimeError("Failed to decode canvas screenshot.")
        return img

    def press_space(self) -> None:
        """Send a Spacebar press to flap or start the game."""
        if self._page is None:
            return
        self._page.keyboard.press("Space")

    def click_canvas_relative(self, x_ratio: float, y_ratio: float) -> None:
        """Click at a normalized (0..1, 0..1) position inside the canvas."""
        if self._page is None:
            return
        box = self.canvas_box
        px = box.x + box.width * x_ratio
        py = box.y + box.height * y_ratio
        self._page.mouse.click(px, py)

    def try_click_play_again(
        self,
        fallback_ratios: Tuple[Tuple[float, float], ...],
        detected_button_px: Optional[Tuple[int, int]] = None,
    ) -> None:
        """Attempt to click 'Play Again' via DOM first, then CV button, then fallback ratios."""
        if self._page is None:
            return

        dom_selectors = (
            "button:has-text('Play Again')",
            "button:has-text('play again')",
            "button:has-text('Restart')",
            "a:has-text('Play Again')",
            "[class*='play-again']",
            "[class*='restart']",
        )
        for selector in dom_selectors:
            try:
                loc = self._page.locator(selector).first
                if loc.is_visible(timeout=50):
                    loc.click(timeout=500)
                    return
            except Exception:
                continue

        if detected_button_px is not None:
            box = self.canvas_box
            self._page.mouse.click(
                box.x + detected_button_px[0],
                box.y + detected_button_px[1],
            )
            return

    def close(self) -> None:
        """Close Playwright and mss resources cleanly."""
        if self._mss is not None:
            try:
                self._mss.close()
            except Exception:
                pass
            self._mss = None
        for obj, method in (
            (self._cdp, "detach"),
            (self._context, "close"),
            (self._browser, "close"),
            (self._pw, "stop"),
        ):
            if obj is not None:
                try:
                    getattr(obj, method)()
                except Exception:
                    pass
        self._cdp = None
        self._context = None
        self._browser = None
        self._pw = None
