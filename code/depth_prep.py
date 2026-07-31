"""EXR -> conditioned depth map for the symmetric stereogram renderer.

Fixes the failure documented in STEREOGRAM_PLAN.md: the old depth maps
(e.g. depthmap_enterprise_v2_full.png) spent nearly the whole 0-1 range on
one flat white saucer blob -- interior structure (rim, bridge, nacelle
struts) contributed almost nothing, so the whole disparity budget bought a
single cardboard pop.

Pipeline:
1. Extract Z from the EXR (sentinel + spurious-backdrop-plane handling
   ported from build_depth_from_exr_v4.py).
2. Linear relief: (zmax - z) / (zmax - zmin) inside the object mask.
3. Range conditioning: blend the linear relief with its own
   histogram-equalized version (`--eq`, default 0.5). Equalization spreads
   interior structure across the range; the blend keeps large-scale shape
   ordering intact.
4. Edge-preserving interior smoothing: blur(relief*mask)/blur(mask),
   masked -- softens sensor/render noise on surfaces WITHOUT moving the
   silhouette (sharp depth edges are correct for the symmetric renderer).
5. Background clamped to exactly 0.

Output: 16-bit grayscale PNG at native EXR resolution (lossless, resized
per render config by the driver) + an 8-bit preview, both to
`intermediary artifacts/`.

CLI: python3 depth_prep.py enterprise2 [--eq 0.5] [--gamma 1.0] [--sigma 2.0]
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
import OpenEXR
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "source art"
OUT = ROOT / "intermediary artifacts"

SENTINEL_CUTOFF = 1000.0
BACKDROP_FRAC_THRESHOLD = 0.40


def extract_z(exr_path: Path) -> np.ndarray:
    f = OpenEXR.File(str(exr_path))
    for part in f.parts:
        for cname, ch in part.channels.items():
            if cname.endswith("Depth.Z"):
                return ch.pixels.astype(np.float32)
    raise ValueError(f"no Depth.Z channel in {exr_path}")


def object_mask(z: np.ndarray) -> np.ndarray:
    finite = z[(z > 0) & (z < SENTINEL_CUTOFF)]
    vals, counts = np.unique(np.round(finite, 2), return_counts=True)
    dominant_val = vals[np.argmax(counts)]
    dominant_frac = counts.max() / finite.size
    if dominant_frac > BACKDROP_FRAC_THRESHOLD:
        print(f"backdrop plane at z={dominant_val:.2f} "
              f"({dominant_frac*100:.0f}% of finite) -- excluding")
        cutoff = dominant_val - 0.3
    else:
        cutoff = SENTINEL_CUTOFF
    return (z > 0) & (z < cutoff)


def condition(z: np.ndarray, mask: np.ndarray, eq: float, gamma: float,
              sigma: float) -> np.ndarray:
    zobj = z[mask]
    zmin, zmax = float(zobj.min()), float(zobj.max())
    relief = np.zeros_like(z, dtype=np.float32)
    relief[mask] = (zmax - z[mask]) / max(zmax - zmin, 1e-6)

    if eq > 0:
        vals = relief[mask]
        order = np.argsort(vals, kind="stable")
        ranks = np.empty_like(order, dtype=np.float32)
        ranks[order] = np.linspace(0, 1, len(vals), dtype=np.float32)
        relief[mask] = (1 - eq) * vals + eq * ranks

    if gamma != 1.0:
        relief[mask] = relief[mask] ** gamma

    if sigma > 0:
        m = mask.astype(np.float32)
        num = cv2.GaussianBlur(relief * m, (0, 0), sigma)
        den = cv2.GaussianBlur(m, (0, 0), sigma)
        smoothed = num / np.maximum(den, 1e-6)
        relief = np.where(mask, smoothed, 0.0)

    return np.clip(relief, 0.0, 1.0)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("name", help="EXR basename in 'source art/' (no ext)")
    ap.add_argument("--eq", type=float, default=0.5)
    ap.add_argument("--gamma", type=float, default=1.0)
    ap.add_argument("--sigma", type=float, default=2.0)
    args = ap.parse_args()

    z = extract_z(SRC / f"{args.name}.exr")
    print("z", z.shape)
    mask = object_mask(z)
    print(f"object pixels {mask.mean()*100:.1f}%")

    relief = condition(z, mask, args.eq, args.gamma, args.sigma)
    print(f"relief interior: min {relief[mask].min():.3f} "
          f"max {relief[mask].max():.3f} std {relief[mask].std():.3f}")

    out16 = (relief * 65535).astype(np.uint16)
    tag = f"{args.name}_eq{args.eq:g}_g{args.gamma:g}"
    cv2.imwrite(str(OUT / f"depth_{tag}.png"), out16)
    prev = Image.fromarray((relief * 255).astype(np.uint8))
    prev.resize((900, round(900 * z.shape[0] / z.shape[1])),
                Image.LANCZOS).save(OUT / f"depth_{tag}_preview.png")
    print("saved", OUT / f"depth_{tag}.png")
