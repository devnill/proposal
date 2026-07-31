"""
Third pass at the "MARRY ME?" stereogram: same flat-plateau depth map as v2,
but encoded against a FINER pattern tile (pattern_tile_fine_full.png,
TILE_PX=150) instead of the ship's 600px tile.

Root cause of v2's illegibility (confirmed by direct measurement): the
letter strokes in the flat depth map are only ~120-150px wide at full
resolution, narrower than one period of the 600px pattern. A depth
feature narrower than the pattern's own repeat unit doesn't contain
enough independent local texture for the eyes to lock onto a consistent
shift -- the flat-plateau fix (removing the extrusion ramp) was necessary
but not sufficient on its own.

S_MAX must equal the fine tile's true period (150px) here, same
requirement as the ship piece at 600px -- otherwise the background
itself renders visibly distorted.
"""
import numpy as np
from PIL import Image

from generate_stereogram_v2 import render_stereogram, autocorrelation_period

OUT_DIR = "/sessions/compassionate-charming-albattani/mnt/outputs"

FINE_TILE_PX = 150
S_MAX = FINE_TILE_PX
S_MIN = 110  # same ~0.73 ratio used for the ship piece

if __name__ == "__main__":
    pattern = Image.open(f"{OUT_DIR}/pattern_tile_fine_full.png").convert("RGB")
    print("pattern size", pattern.size)

    depth = np.asarray(Image.open(f"{OUT_DIR}/depthmap_marryme_flat_full.png"), dtype=np.float32) / 255.0
    print("depth canvas", depth.shape)

    stereo = render_stereogram(depth, pattern, s_max=S_MAX, s_min=S_MIN)
    stereo.save(f"{OUT_DIR}/stereogram_marryme_v3_full.png")
    print("saved stereogram", stereo.size)

    arr = np.asarray(stereo.convert("L"))
    bg_row = arr[10, :]
    bg_lag, bg_score = autocorrelation_period(bg_row, max_lag=250, min_lag=60)

    fg_rows_idx = np.where(depth.max(axis=1) > 0.5)[0]
    if len(fg_rows_idx):
        fg_y = fg_rows_idx[len(fg_rows_idx) // 2]
        fg_row_depth = depth[fg_y, :]
        fg_cols = np.where(fg_row_depth > 0.5)[0]
        fg_lag, fg_score = (None, None)
        if len(fg_cols) > 100:
            seg = arr[fg_y, fg_cols[0]:fg_cols[-1]]
            if len(seg) > 300:
                fg_lag, fg_score = autocorrelation_period(seg, max_lag=250, min_lag=60)
        print(f"background period ~{bg_lag}px (expect ~{S_MAX}), "
              f"foreground period ~{fg_lag}px (expect ~{S_MIN}) "
              f"scores bg={bg_score:.2f} fg={fg_score}")

    # crop a native-resolution region around the text for direct visual review
    rows = np.where(depth.max(axis=1) > 0)[0]
    cols = np.where(depth.max(axis=0) > 0)[0]
    r0, r1 = max(rows.min() - 100, 0), min(rows.max() + 100, depth.shape[0])
    c0, c1 = max(cols.min() - 100, 0), min(cols.max() + 100, depth.shape[1])
    crop = stereo.crop((c0, r0, c1, r1))
    crop.save(f"{OUT_DIR}/stereogram_marryme_v3_crop.png")
    print("saved crop", crop.size)
