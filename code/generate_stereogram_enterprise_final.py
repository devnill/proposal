"""
Final ship stereogram, re-rendered against pattern_tile_final.png -- the
SAME shared cover-art pattern (600px macro nebula tile + fine pink-noise
overlay, see build_pattern_pink_noise_overlay.py) now also used for the
MARRY ME piece. Both posters must use this identical pattern so they look
the same when not viewed in stereo; only the depth maps differ.

The pink-noise overlay was added to help the MARRY ME text read clearly,
but per Yankelevsky et al. 2015, pink noise doesn't hurt (and if anything
mildly helps response time for) smooth low-resolution depth content like
the ship silhouette, so there's no legibility trade-off in sharing it.
"""
import numpy as np
from PIL import Image

from generate_stereogram_v2 import render_stereogram, autocorrelation_period, S_MAX, S_MIN

OUT_DIR = "/sessions/compassionate-charming-albattani/mnt/outputs"

if __name__ == "__main__":
    pattern = Image.open(f"{OUT_DIR}/pattern_tile_final.png").convert("RGB")
    print("pattern size", pattern.size)

    depth = np.load(f"{OUT_DIR}/enterprise_depth_from_exr.npy")
    print("depth canvas", depth.shape)

    stereo = render_stereogram(depth, pattern, s_max=S_MAX, s_min=S_MIN)
    stereo.save(f"{OUT_DIR}/stereogram_enterprise_final.png")
    print("saved stereogram", stereo.size)

    arr = np.asarray(stereo.convert("L"))
    bg_row = arr[10, :]
    bg_lag, bg_score = autocorrelation_period(bg_row)
    print(f"background period ~{bg_lag}px (expect ~{S_MAX}) score={bg_score:.2f}")

    full_small = stereo.resize((stereo.width // 6, stereo.height // 6), Image.LANCZOS)
    full_small.save(f"{OUT_DIR}/stereogram_enterprise_final_preview.png")
