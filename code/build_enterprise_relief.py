"""
Synthesize a domed/bevelled 3D relief from the (flat, uniform-255) ship
silhouette in enterprise.png, since that file carries shape but no actual
depth gradient (checked directly: every interior pixel is exactly 255,
std=0 -- confirmed on both the original 1920x1080 render and the
re-rendered 7200x5400 version).

Technique: a single distance-transform over the whole silhouette (same
core idea as generate_stereogram.py's _dome() helper). This isn't
segmented per-component (saucer vs hull vs nacelles) since the silhouette
is one connected blob in this render -- but a plain distance transform
still gives a reasonable automatic approximation of real proportions: wide
regions (the saucer) get taller domes because points there are far from
any edge, while narrow connectors (the neck, pylons) naturally stay low,
which roughly matches the ship's real relative proportions without manual
per-part tuning.
"""
import numpy as np
import cv2
from PIL import Image

SRC_DIR = "/sessions/compassionate-charming-albattani/mnt/stereogram"
OUT_DIR = "/sessions/compassionate-charming-albattani/mnt/outputs"

if __name__ == "__main__":
    im = Image.open(f"{SRC_DIR}/enterprise.png").convert("L")
    print("input size", im.size)
    mask = (np.asarray(im) > 5).astype(np.uint8)

    dist = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    dmax = dist.max()
    norm = dist / max(dmax, 1e-6)

    base = 0.22  # minimum height at the very edge of the silhouette, so the
                 # ship doesn't taper all the way down to zero right at its
                 # own outline (which would look like a knife-edge rather
                 # than a rounded hull)
    relief = np.where(mask > 0, base + norm * (1 - base), 0.0).astype(np.float32)
    relief = cv2.GaussianBlur(relief, (0, 0), 3.0)
    relief = np.where(mask > 0, relief, 0.0)  # re-clamp background to exactly 0 after blur

    out = (np.clip(relief, 0, 1) * 255).astype(np.uint8)
    Image.fromarray(out).save(f"{OUT_DIR}/enterprise_relief_full.png")
    print("saved relief, shape", out.shape, "max", out.max(),
          "interior std", out[mask > 0].std())
