"""
Generalized depth extraction, fixing a false-positive in v3's backdrop
detection. v3 always treated the single most common finite z-value as a
spurious backdrop plane and excluded it -- correct for the ship renders
(enterprise2/3), where a real backdrop plane covered ~83-85% of the frame.
But for coffee.exr, the true background is properly the 1e10 sentinel
(85.7% of pixels), and the finite range (14.3% of pixels, spanning
20.08-24.59) is genuine object geometry with a naturally common surface
value (e.g. a flat rim or base) covering only ~0.5% of finite pixels --
v3's heuristic wrongly treated that as a backdrop plateau and cut off 96%
of the real object.

Fix: only exclude the dominant finite value as a "backdrop plane" if it
covers a large majority (>40%) of finite pixels. Otherwise trust the
sentinel cutoff alone -- all finite z is real object.
"""
import sys
import numpy as np
import OpenEXR
from PIL import Image
import cv2

SRC_DIR = "/sessions/compassionate-charming-albattani/mnt/stereogram"
OUT_DIR = "/sessions/compassionate-charming-albattani/mnt/outputs"

SENTINEL_CUTOFF = 1000.0
BACKDROP_FRAC_THRESHOLD = 0.40  # only treat the dominant value as a spurious
                                  # backdrop plane if it covers this much of
                                  # the finite pixels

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
    dominant_val = vals[np.argmax(counts)]
    dominant_frac = counts.max() / finite.size
    print(f"dominant finite z value: {dominant_val:.3f} ({dominant_frac*100:.1f}% of finite pixels)")

    if dominant_frac > BACKDROP_FRAC_THRESHOLD:
        print("-> treating as a spurious backdrop plane, excluding")
        ship_cutoff = dominant_val - 0.3
    else:
        print("-> not dominant enough to be a backdrop plane; treating as real geometry")
        ship_cutoff = SENTINEL_CUTOFF

    mask = (z > 0) & (z < ship_cutoff)
    print("object pixel count", mask.sum(), "fraction", mask.sum() / mask.size)

    zobj = z[mask]
    zmin, zmax = zobj.min(), zobj.max()
    print("object z range", zmin, zmax)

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
