"""
Quantize the coffee mug's continuous depth gradient into discrete flat
bands ("posterize"), to fix a smeared/blurry look in the rendered
stereogram.

Root cause: the mug's visible surface is one smooth, continuously-curving
gradient across nearly its entire width (a classic revolved/cylindrical
shape has no flat plateau anywhere on its front face), unlike the ship
(relatively flat panel sections -- saucer top, hull sides -- with sharp
discontinuities between them) or the letters (deliberately flat plateaus).
In phase-accumulation SIRDS, a continuously changing depth means the local
compression rate changes continuously too, so the pattern is stretched by
a constantly-varying amount as you move across the surface -- this reads
as smeared/blurry rather than a crisp repeating tile, same underlying
mechanism (just continuous instead of discrete) as the "avoid smooth
ramps, use clean flat depth with discontinuities at boundaries" principle
already applied to the letters.

Fix: quantize the continuous [0,1] relief into a handful of discrete flat
levels. This trades continuous "photographic" shading for a stepped/
contour-map look, but each band renders with a crisp, locally-uniform
compression -- much cleaner in a stereogram, same tradeoff already made
for the flat-plateau letters.
"""
import numpy as np
from PIL import Image

OUT_DIR = "/sessions/compassionate-charming-albattani/mnt/outputs"

N_LEVELS = 6  # discrete depth bands (0 = background, 1..N_LEVELS = object)

if __name__ == "__main__":
    relief = np.load(f"{OUT_DIR}/coffee_depth_from_exr.npy")
    mask = relief > 0.001

    # quantize only the object's own relief range (not 0-1 overall, since
    # the object doesn't use the full range) so the bands are evenly
    # spaced across the mug's actual depth variation
    obj_vals = relief[mask]
    vmin, vmax = obj_vals.min(), obj_vals.max()
    normalized = np.clip((relief - vmin) / max(vmax - vmin, 1e-6), 0, 1)

    levels = np.round(normalized * N_LEVELS) / N_LEVELS
    posterized = np.where(mask, levels, 0.0).astype(np.float32)

    # tiny blur purely to anti-alias the new band edges (not to reintroduce gradient)
    import cv2
    posterized = cv2.GaussianBlur(posterized, (0, 0), 1.2)
    posterized = np.clip(posterized, 0, 1)

    np.save(f"{OUT_DIR}/coffee_posterized_depth.npy", posterized)
    preview = (posterized * 255).astype(np.uint8)
    Image.fromarray(preview).resize((900, 675), Image.LANCZOS).save(
        f"{OUT_DIR}/coffee_posterized_depth_preview.png")
    print("saved posterized depth", posterized.shape, "levels", N_LEVELS)
