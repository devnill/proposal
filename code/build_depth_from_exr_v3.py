"""
Corrected depth extraction for the angle-comparison renders. First attempt
(build_depth_from_exr_v2.py) used a single "z < 1000 = ship" cutoff, which
was wrong: these renders include a large flat backdrop PLANE hit at a
uniform finite distance (not the true 1e10 no-hit sentinel), e.g.
enterprise2's backdrop sits at z=26.341 covering ~83% of the frame, and
enterprise3's at z=33.005 covering ~85% -- both got misclassified as "ship"
by a naive threshold, though the bug was hard to spot visually because the
backdrop pixels' relief value ended up near 0 (they sit at the far end of
whatever z-range was used for normalization) and so happened to render as
near-black, i.e. visually similar to true background despite being the
wrong mask underneath.

Fix: auto-detect the backdrop plateau as the most common z value among
finite (non-1e10-sentinel) pixels -- a real, disconnected, blob-shaped
ship silhouette should not have millions of pixels at one exact z value,
so the dominant mode below the sentinel is reliably the backdrop plane,
not the ship. Threshold just below that plateau.
"""
import sys
import numpy as np
import OpenEXR
from PIL import Image
import cv2

SRC_DIR = "/sessions/compassionate-charming-albattani/mnt/stereogram"
OUT_DIR = "/sessions/compassionate-charming-albattani/mnt/outputs"

SENTINEL_CUTOFF = 1000.0  # anything at/above this is the true "no geometry hit" sentinel (1e10)

if __name__ == "__main__":
    name = sys.argv[1]
    f = OpenEXR.File(f"{SRC_DIR}/{name}.exr")
    depth_part = None
    for part in f.parts:
        if "ViewLayer.Depth.Z" in part.channels:
            depth_part = part
            break
    z = depth_part.channels["ViewLayer.Depth.Z"].pixels.astype(np.float32)
    print(name, "z shape", z.shape)

    finite = z[(z > 0) & (z < SENTINEL_CUTOFF)]
    vals, counts = np.unique(np.round(finite, 2), return_counts=True)
    backdrop_val = vals[np.argmax(counts)]
    backdrop_frac = counts.max() / finite.size
    print(f"detected backdrop plateau: z={backdrop_val:.3f} ({backdrop_frac*100:.1f}% of finite pixels)")

    ship_cutoff = backdrop_val - 0.3
    mask = (z > 0) & (z < ship_cutoff)
    print("ship pixel count", mask.sum(), "fraction", mask.sum() / mask.size)

    zship = z[mask]
    zmin, zmax = zship.min(), zship.max()
    print("ship z range", zmin, zmax)

    relief = np.zeros_like(z, dtype=np.float32)
    relief[mask] = (zmax - z[mask]) / max(zmax - zmin, 1e-6)

    mask_u8 = (mask.astype(np.uint8)) * 255
    mask_blur = cv2.GaussianBlur(mask_u8.astype(np.float32) / 255.0, (0, 0), 1.5)
    relief_blur = cv2.GaussianBlur(relief, (0, 0), 1.5)
    relief_final = np.where(mask, relief, relief_blur * mask_blur)
    relief_final = np.clip(relief_final, 0, 1)

    np.save(f"{OUT_DIR}/{name}_depth_from_exr.npy", relief_final)

    preview = (relief_final * 255).astype(np.uint8)
    Image.fromarray(preview).resize((900, 675), Image.LANCZOS).save(
        f"{OUT_DIR}/{name}_depth_from_exr_preview.png")

    print("saved. relief stats: min", relief_final.min(), "max", relief_final.max(),
          "interior std", relief_final[mask].std())
