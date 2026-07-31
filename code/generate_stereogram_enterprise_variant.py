"""
Render a ship stereogram variant from a given depth .npy, against the same
shared pattern_tile_final.png, for angle comparison (enterprise vs
enterprise2 vs enterprise3).
"""
import sys
import numpy as np
from PIL import Image

from generate_stereogram_v2 import render_stereogram, autocorrelation_period, S_MAX, S_MIN

OUT_DIR = "/sessions/compassionate-charming-albattani/mnt/outputs"

if __name__ == "__main__":
    name = sys.argv[1]  # e.g. "enterprise3"
    pattern = Image.open(f"{OUT_DIR}/pattern_tile_final.png").convert("RGB")
    depth = np.load(f"{OUT_DIR}/{name}_depth_from_exr.npy")
    print(name, "depth canvas", depth.shape)

    stereo = render_stereogram(depth, pattern, s_max=S_MAX, s_min=S_MIN)
    stereo.save(f"{OUT_DIR}/stereogram_{name}_final.png")

    arr = np.asarray(stereo.convert("L"))
    bg_lag, bg_score = autocorrelation_period(arr[10, :])
    print(f"background period ~{bg_lag}px (expect ~{S_MAX}) score={bg_score:.2f}")

    stereo.resize((stereo.width // 6, stereo.height // 6), Image.LANCZOS).save(
        f"{OUT_DIR}/stereogram_{name}_final_preview.png")
    print("saved", stereo.size)
