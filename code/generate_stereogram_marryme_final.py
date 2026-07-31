"""
Final MARRY ME? stereogram, rendered against pattern_tile_final.png -- the
same shared cover-art pattern file used for the ship stereogram (see
generate_stereogram_enterprise_final.py), so the two posters are pixel-
identical in their background/cover appearance and differ only where each
one's own depth map encodes a shape.
"""
import numpy as np
from PIL import Image

from generate_stereogram_v2 import render_stereogram, autocorrelation_period, S_MAX, S_MIN

OUT_DIR = "/sessions/compassionate-charming-albattani/mnt/outputs"

if __name__ == "__main__":
    pattern = Image.open(f"{OUT_DIR}/pattern_tile_final.png").convert("RGB")
    print("pattern size", pattern.size)

    depth = np.asarray(Image.open(f"{OUT_DIR}/depthmap_marryme_final.png"), dtype=np.float32) / 255.0
    print("depth canvas", depth.shape)

    stereo = render_stereogram(depth, pattern, s_max=S_MAX, s_min=S_MIN)
    stereo.save(f"{OUT_DIR}/stereogram_marryme_final.png")
    print("saved stereogram", stereo.size)

    arr = np.asarray(stereo.convert("L"))
    bg_row = arr[10, :]
    bg_lag, bg_score = autocorrelation_period(bg_row)
    print(f"background period ~{bg_lag}px (expect ~{S_MAX}) score={bg_score:.2f}")

    rows = np.where(depth.max(axis=1) > 0)[0]
    cols = np.where(depth.max(axis=0) > 0)[0]
    r0, r1 = max(rows.min() - 150, 0), min(rows.max() + 150, depth.shape[0])
    c0, c1 = max(cols.min() - 150, 0), min(cols.max() + 150, depth.shape[1])
    crop = stereo.crop((c0, r0, c1, r1))
    crop.resize((crop.width // 2, crop.height // 2), Image.LANCZOS).save(
        f"{OUT_DIR}/stereogram_marryme_final_crop_preview.png")

    full_small = stereo.resize((stereo.width // 6, stereo.height // 6), Image.LANCZOS)
    full_small.save(f"{OUT_DIR}/stereogram_marryme_final_preview.png")
