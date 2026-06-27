"""
Screenshot capture with latency optimizations:
- JPEG output (3–5× faster encode vs PNG)
- Primary-monitor targeting (skip multi-monitor composite)
- Downscale to max width before save (VL models don't need 4K)
"""

import os
import time
from io import BytesIO

import mss
from PIL import Image

from config import (
    SCREENSHOT_DIR,
    SCREENSHOT_QUALITY,
    IMAGE_MAX_WIDTH,
    CAPTURE_MONITOR,
)

# Create output directory once at import time, not per-call
os.makedirs(SCREENSHOT_DIR, exist_ok=True)


def _downscale(img: Image.Image, max_width: int) -> Image.Image:
    """Downscale image to max_width while preserving aspect ratio.
    Returns the original image unchanged if it's already smaller.
    """
    w, h = img.size
    if w <= max_width:
        return img
    ratio = max_width / w
    new_size = (max_width, int(h * ratio))
    return img.resize(new_size, Image.LANCZOS)


def capture_screen(
    output_path: str | None = None,
    max_width: int = IMAGE_MAX_WIDTH,
    quality: int = SCREENSHOT_QUALITY,
    monitor: int = CAPTURE_MONITOR,
) -> tuple[str, float]:
    """Capture and save an optimized screenshot.

    Returns:
        (path, elapsed_seconds) — path to saved JPEG and capture duration.
    """
    t0 = time.perf_counter()

    if output_path is None:
        output_path = os.path.join(SCREENSHOT_DIR, "latest.jpg")

    with mss.mss() as sct:
        # Grab only the target monitor (1 = primary, avoids multi-monitor overhead)
        mon = sct.monitors[monitor]
        raw = sct.grab(mon)

        # Convert to Pillow image (mss gives BGRA, Pillow expects RGB)
        img = Image.frombytes("RGB", raw.size, raw.bgra, "raw", "BGRX")

    # Downscale — this is the single biggest latency win for VL inference
    img = _downscale(img, max_width)

    # Save as JPEG (much faster encode than PNG, good enough for VL models)
    img.save(output_path, "JPEG", quality=quality, optimize=False)

    elapsed = time.perf_counter() - t0
    return output_path, elapsed


if __name__ == "__main__":
    path, elapsed = capture_screen()
    size_kb = os.path.getsize(path) / 1024
    print(f"Screenshot saved: {path} ({size_kb:.0f} KB, {elapsed:.3f}s)")
