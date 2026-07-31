"""Driver: conditioned depth + pattern strip -> stereogram + verification.

CLI: python3 render_proof.py DEPTH_PNG [--preset screen|print]
     [--mu 0.25] [--pattern path] [--tag name]

Depth is the 16-bit PNG from depth_prep.py (any resolution; resized to the
preset). Output goes to 'output art/' (per CLAUDE.md: candidates live
there until they meet the reference bar), decode previews next to it.
"""
import argparse
import time
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from stereogram_core import PRESETS, render_stereogram
from verify_stereogram import verify

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "output art"
INTER = ROOT / "intermediary artifacts"

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("depth")
    ap.add_argument("--preset", default="screen", choices=list(PRESETS))
    ap.add_argument("--mu", type=float, default=None)
    ap.add_argument("--pattern", default=None)
    ap.add_argument("--tag", default="proof")
    ap.add_argument("--invert", action="store_true",
                    help="flip depth polarity (for maps where white = far, "
                         "e.g. raw z-buffers; this pipeline wants white = "
                         "near)")
    ap.add_argument("--autorange", action="store_true",
                    help="stretch the map's actual value range to [0,1] "
                         "(for low-contrast depth images)")
    ap.add_argument("--no-verify", action="store_true",
                    help="skip verification (run verify_stereogram.py "
                         "separately -- print-res render + verify together "
                         "can exceed the 45s tool-call ceiling)")
    args = ap.parse_args()

    cfg = PRESETS[args.preset]
    if args.mu is not None:
        cfg = replace(cfg, depth_gain=args.mu)
    print(cfg.describe())

    d16 = cv2.imread(args.depth, cv2.IMREAD_UNCHANGED)
    if d16 is None:
        raise SystemExit(f"cannot read {args.depth}")
    if d16.ndim == 3:  # RGB(A) depth image -- collapse to grayscale
        d16 = cv2.cvtColor(d16[..., :3], cv2.COLOR_BGR2GRAY)
    if np.issubdtype(d16.dtype, np.floating):
        depth = d16.astype(np.float32)
    else:
        depth = d16.astype(np.float32) / float(np.iinfo(d16.dtype).max)
    if args.invert:
        depth = depth.max() - depth
    if args.autorange:
        lo, hi = float(depth.min()), float(depth.max())
        depth = (depth - lo) / max(hi - lo, 1e-6)
    depth = np.clip(depth, 0.0, 1.0)

    # Fit to the canvas preserving aspect (letterbox with far-plane zeros)
    # rather than stretching -- arbitrary depth maps aren't all 4:3.
    dh, dw = depth.shape
    if (dw, dh) != (cfg.width, cfg.height):
        scale = min(cfg.width / dw, cfg.height / dh)
        nw, nh = round(dw * scale), round(dh * scale)
        interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
        fitted = cv2.resize(depth, (nw, nh), interpolation=interp)
        canvas = np.zeros((cfg.height, cfg.width), dtype=np.float32)
        y0 = (cfg.height - nh) // 2
        x0 = (cfg.width - nw) // 2
        canvas[y0:y0 + nh, x0:x0 + nw] = fitted
        depth = canvas

    pattern_path = args.pattern or \
        INTER / f"pattern_strip_{cfg.name}_s{cfg.s_max}.png"
    pattern = Image.open(pattern_path)

    t0 = time.time()
    img = render_stereogram(depth, pattern, cfg)
    print(f"render {time.time()-t0:.1f}s")

    stem = f"stereogram_{args.tag}_{cfg.name}_mu{cfg.depth_gain:g}"
    out_path = OUT / f"{stem}.png"
    img.save(out_path)
    print("saved", out_path)

    depth_npy = str(INTER / f"_{stem}_depth.npy")
    np.save(depth_npy, depth)
    if not args.no_verify:
        verify(str(out_path), cfg.s_max, cfg.depth_gain, depth_npy,
               str(INTER / stem))
