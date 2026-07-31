"""Render-facing pattern strip builder: adapts the validated cover-art v3
pipeline (build_cover_art_v3.py, see PLAN.md iterations 1-14) to emit a
strip the stereogram renderer can actually use:

- width EXACTLY cfg.s_max (background separation == pattern period is
  non-negotiable, see STEREOGRAM_PLAN.md);
- full cfg.height tall, seamless horizontally only, varying freely
  vertically (the validated v3 architecture);
- color wash / hue drift applied Y-ONLY: the renderer propagates pattern
  columns horizontally, so any x-variation slower than the period cannot
  survive rendering -- vertical color banding is exactly what the Romulan
  Encounter reference does anyway;
- fine speckle boosted: fusion locks onto fine local contrast, and the
  strip gets a local-contrast audit at the end (dead low-contrast regions
  are where a viewer loses the 3D lock).

Reuses build_cover_art_v3's functions by import + module-global override
rather than copying 700 lines of validated code.

CLI: python3 build_pattern_strip.py [--preset screen|print]
     [--speckle 0.09] [--seed-base 1]
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "code"))

import build_cover_art_v3 as art  # noqa: E402
from stereogram_core import PRESETS  # noqa: E402
from verify_stereogram import local_contrast_map  # noqa: E402

OUT = ROOT / "intermediary artifacts"


def build_strip(cfg, speckle_density: float = 0.09, seed_base: int = 1,
                wash_flatten: float = 0.75):
    art.SRC_DIR = str(ROOT / "source art")
    art.OUT_DIR = str(OUT)
    art.RES_SCALE = cfg.width / 1800.0

    s_max, h = cfg.s_max, cfg.height

    panel_paths = art._slice_composite_panels(
        f"{art.SRC_DIR}/nasa_four_famous_nebulae.jpg", 4)
    detail_sources = [
        f"{art.SRC_DIR}/nasa_pillars_of_creation.jpg",
        f"{art.SRC_DIR}/nasa_mountains_of_creation.jpg",
    ] + panel_paths

    strip = art.build_detail_strip(detail_sources, s_max, h)

    stars = art.add_star_speckle((h, s_max), seed=3,
                                 density=speckle_density,
                                 radius=0.7 * art.RES_SCALE)
    strip = strip + stars[..., None] * np.array([1.0, 0.97, 0.85]) * 0.8
    del stars

    # Y-only color wash: build a narrow full-height wash and collapse it to
    # a per-row color profile (broadcast across the strip width).
    wash_sources = [
        f"{art.SRC_DIR}/nasa_pillars_of_creation.jpg",
        f"{art.SRC_DIR}/nasa_eagle_nebula_wise.jpg",
        f"{art.SRC_DIR}/nasa_mountains_of_creation.jpg",
        f"{art.SRC_DIR}/nasa_four_famous_nebulae.jpg",
    ]
    wash = art.color_wash(wash_sources, 240, h)
    wash_rows = wash.mean(axis=1)  # (h, 3)
    del wash

    # Flatten the wash's per-row LUMINANCE while keeping its hue drift.
    # Feedback on the first proofs: the middle of the poster read visibly
    # lighter than the top/bottom. The wash profile is the only y-brightness
    # driver (detail segments are already mean/std matched), so pull each
    # row's luminance toward the global mean by `wash_flatten` (1 = fully
    # uniform brightness, 0 = old behavior), preserving the per-row color
    # DIRECTION so the vertical color banding the references show survives.
    luma = wash_rows.mean(axis=1, keepdims=True)          # (h, 1)
    target = float(luma.mean())
    wash_rows = wash_rows + wash_flatten * (target - luma)

    final = strip + wash_rows[:, None, :]
    del strip

    # Y-only hue field for the duotone recolor.
    hue_col = art.smooth_noise_field(64, h, seed=42 + seed_base,
                                     down=3, blur_frac=0.20).mean(axis=1)
    hue_field = np.broadcast_to(hue_col[:, None], (h, s_max)).copy()
    final = art.duotone_recolor(final, hue_field)
    return final.astype(np.uint8)


def contrast_audit(strip_u8: np.ndarray, thresh: float = 4.0,
                   res_scale: float = 1.0) -> float:
    # Window scales with rendering resolution: a fixed 9px window on a 4x
    # print-res strip measures within-grain smoothness, not the physical
    # local contrast a viewer's eye integrates (flagged 11.5% dead on a
    # strip that was actually fine once downsampled to matched scale).
    gray = cv2.cvtColor(strip_u8, cv2.COLOR_RGB2GRAY)
    contrast = local_contrast_map(gray, win=max(9, round(9 * res_scale)))
    dead = float((contrast < thresh).mean())
    print(f"local-contrast audit: median {np.median(contrast):.1f}, "
          f"dead(<{thresh}) fraction {dead*100:.2f}%")
    return dead


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", default="screen", choices=list(PRESETS))
    ap.add_argument("--speckle", type=float, default=0.09)
    ap.add_argument("--seed-base", type=int, default=1)
    ap.add_argument("--wash-flatten", type=float, default=0.75,
                    help="0 = full wash brightness swing, 1 = uniform "
                         "row brightness (hue drift kept either way)")
    args = ap.parse_args()

    cfg = PRESETS[args.preset]
    print(cfg.describe())
    strip = build_strip(cfg, args.speckle, args.seed_base,
                        args.wash_flatten)
    dead = contrast_audit(strip, res_scale=cfg.width / 1800.0)
    if dead > 0.05:
        print(f"WARNING: {dead*100:.1f}% of the strip is low-contrast -- "
              "fusion will be weak there (raise --speckle?)")

    out_path = OUT / f"pattern_strip_{cfg.name}_s{cfg.s_max}.png"
    Image.fromarray(strip).save(out_path)
    print("saved", out_path, strip.shape)
