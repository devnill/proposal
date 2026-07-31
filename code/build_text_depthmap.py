"""Text depth map builder, tuned for READABILITY of the hidden text.

What makes hidden text readable in a stereogram (vs. a shape like the
ship):

- ONE flat depth plane. Text carried by a depth gradient (domes/bevelled
  3D letters spanning the whole range) distorts letterforms -- the eye
  reads text by silhouette, so every letter should sit at a single, common
  disparity step. `--plane` sets it (default 0.8).
- A SMALL rounded shoulder at the edges (distance-transform ramp, default
  18% of the em size's stroke width) -- a few px of bevel avoids the
  shimmer/aliasing a razor hard step causes, without visibly rounding the
  letters.
- BIG and BOLD. Stroke width must comfortably exceed the max disparity
  delta (~14% of s_max at mu=0.25, i.e. ~68px at print scale) or strokes
  shear apart. Poppins-Bold at two-line poster fill gives ~150-200px
  strokes at print res.
- Generous line gap and letter spacing: depth spreads horizontally by up
  to one separation; crowded glyphs bleed into each other.

Output: 16-bit PNG (7200x5400) + preview into `intermediary artifacts/`,
ready for render_proof.py.

CLI: python3 build_text_depthmap.py "Marry|me?" [--plane 0.8]
     [--fill 0.72] [--bevel-frac 0.18] [--tag marryme]
('|' separates lines)
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "intermediary artifacts"

W, H = 7200, 5400
FONTS = [
    "/usr/share/fonts/truetype/google-fonts/Poppins-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
]


def load_font(size: int) -> ImageFont.FreeTypeFont:
    for p in FONTS:
        if Path(p).exists():
            return ImageFont.truetype(p, size)
    raise SystemExit("no usable bold font found")


def render_text_mask(lines: list[str], fill: float, tracking: float = 0.04,
                     line_gap: float = 0.35) -> np.ndarray:
    """Binary (float 0/1) mask of the text block, centered, sized so the
    longest line spans `fill` of the canvas width. `tracking` adds letter
    spacing (fraction of em) -- crowded glyphs bleed together in depth."""
    size = 200  # measure at a reference size, then scale up
    font = load_font(size)

    def line_width(font, text, trk_px):
        w = 0
        for ch in text:
            bbox = font.getbbox(ch)
            w += font.getlength(ch) + trk_px
        return w - trk_px if text else 0

    trk_px = tracking * size
    widest = max(line_width(font, ln, trk_px) for ln in lines)
    scale = (W * fill) / max(widest, 1)
    size = int(size * scale)
    font = load_font(size)
    trk_px = tracking * size

    asc, desc = font.getmetrics()
    line_h = asc + desc
    gap = int(line_h * line_gap)
    block_h = len(lines) * line_h + (len(lines) - 1) * gap

    img = Image.new("L", (W, H), 0)
    draw = ImageDraw.Draw(img)
    y = (H - block_h) // 2
    for ln in lines:
        lw = line_width(font, ln, trk_px)
        x = (W - lw) / 2
        for ch in ln:
            draw.text((x, y), ch, fill=255, font=font)
            x += font.getlength(ch) + trk_px
        y += line_h + gap
    return (np.asarray(img, dtype=np.float32) / 255.0 > 0.5).astype(
        np.float32)


def bevel(mask: np.ndarray, bevel_px: int, plane: float) -> np.ndarray:
    """Flat plane at `plane` with a distance-transform shoulder: depth
    ramps 0 -> plane over the outermost `bevel_px` inside the silhouette,
    flat everywhere deeper inside."""
    dist = cv2.distanceTransform((mask > 0.5).astype(np.uint8),
                                 cv2.DIST_L2, 5)
    return plane * np.clip(dist / max(bevel_px, 1), 0.0, 1.0)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("text", help="lines separated by '|'")
    ap.add_argument("--plane", type=float, default=0.8)
    ap.add_argument("--fill", type=float, default=0.72)
    ap.add_argument("--bevel-frac", type=float, default=0.18,
                    help="bevel width as a fraction of median stroke width")
    ap.add_argument("--tag", default=None)
    args = ap.parse_args()

    lines = args.text.split("|")
    mask = render_text_mask(lines, args.fill)

    # Median stroke half-width via distance transform: robust way to size
    # the bevel relative to how bold the rendered text actually is.
    dist = cv2.distanceTransform((mask > 0.5).astype(np.uint8),
                                 cv2.DIST_L2, 5)
    interior = dist[dist > 0]
    stroke_w = 2 * float(np.percentile(interior, 75))
    bevel_px = max(3, int(stroke_w * args.bevel_frac))
    print(f"stroke width ~{stroke_w:.0f}px, bevel {bevel_px}px, "
          f"coverage {mask.mean()*100:.1f}%")

    depth = bevel(mask, bevel_px, args.plane)

    tag = args.tag or "text"
    out16 = (depth * 65535).astype(np.uint16)
    cv2.imwrite(str(OUT / f"depth_{tag}.png"), out16)
    Image.fromarray((depth * 255).astype(np.uint8)).resize(
        (900, 675), Image.LANCZOS).save(OUT / f"depth_{tag}_preview.png")
    print("saved", OUT / f"depth_{tag}.png")
