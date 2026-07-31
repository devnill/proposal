"""
Extract a proper depth map from the raw Z pass in enterprise.exr, replacing
both the flattened 16-bit PNG (destroyed by PIL's convert("L") clipping)
and the earlier PNG's own limited dynamic range.

The EXR's 'ViewLayer.Depth.Z' channel is true linear camera distance (in
Blender units), not a pre-normalized 0-1 depth. Background renders as a
uniform plateau (~23.4935, with only float rounding noise) since Transparent
Film didn't end up producing a usable alpha split here -- instead, the
background is identified directly from the Z values themselves: real ship
geometry occupies a clearly separated range (10.72 to ~23.39), with a clean
gap before the background plateau at 23.4935+, so a simple threshold
reliably separates the two.

Depth semantics: SMALLER Z = closer to camera = should pop OUT more (higher
relief value). Normalize so the nearest point maps to 1.0 and the farthest
visible ship surface maps to a low-but-nonzero base value, background to
exactly 0.
"""
import numpy as np
import OpenEXR
from PIL import Image
import cv2

SRC_DIR = "/sessions/compassionate-charming-albattani/mnt/stereogram"
OUT_DIR = "/sessions/compassionate-charming-albattani/mnt/outputs"

BG_THRESHOLD = 23.4  # empirically: real gap between ship max (~23.39) and
                      # the uniform background plateau (~23.4935)

if __name__ == "__main__":
    f = OpenEXR.File(f"{SRC_DIR}/enterprise.exr")
    depth_part = None
    for part in f.parts:
        if "ViewLayer.Depth.Z" in part.channels:
            depth_part = part
            break
    z = depth_part.channels["ViewLayer.Depth.Z"].pixels.astype(np.float32)
    print("z shape", z.shape, "min", z.min(), "max", z.max())

    mask = z < BG_THRESHOLD
    print("ship pixel count", mask.sum(), "fraction", mask.sum() / mask.size)

    zship = z[mask]
    zmin, zmax = zship.min(), zship.max()
    print("ship z range", zmin, zmax)

    # invert (closer = higher relief) and normalize to [0, 1] within the ship
    relief = np.zeros_like(z, dtype=np.float32)
    relief[mask] = (zmax - z[mask]) / max(zmax - zmin, 1e-6)

    # small edge feather to avoid a razor-sharp mask boundary (anti-alias
    # the silhouette edge so it doesn't look cut out with scissors)
    mask_u8 = (mask.astype(np.uint8)) * 255
    mask_blur = cv2.GaussianBlur(mask_u8.astype(np.float32) / 255.0, (0, 0), 1.5)
    relief_blur = cv2.GaussianBlur(relief, (0, 0), 1.5)
    relief_final = np.where(mask, relief, relief_blur * mask_blur)
    relief_final = np.clip(relief_final, 0, 1)

    out16 = (relief_final * 65535).astype(np.uint16)
    Image.fromarray(out16, mode="I;16").save(f"{OUT_DIR}/enterprise_depth_from_exr.png")

    # float32 .npy for full-precision use by the stereogram renderer directly
    np.save(f"{OUT_DIR}/enterprise_depth_from_exr.npy", relief_final)

    preview = (relief_final * 255).astype(np.uint8)
    Image.fromarray(preview).resize((900, 675), Image.LANCZOS).save(
        f"{OUT_DIR}/enterprise_depth_from_exr_preview.png")

    print("saved. relief stats: min", relief_final.min(), "max", relief_final.max(),
          "interior std", relief_final[mask].std())
