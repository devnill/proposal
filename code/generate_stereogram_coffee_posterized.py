import numpy as np
from PIL import Image

from generate_stereogram_v2 import render_stereogram, autocorrelation_period, S_MAX, S_MIN

OUT_DIR = "/sessions/compassionate-charming-albattani/mnt/outputs"

if __name__ == "__main__":
    pattern = Image.open(f"{OUT_DIR}/pattern_tile_final.png").convert("RGB")
    depth = np.load(f"{OUT_DIR}/coffee_posterized_depth.npy")
    print("depth canvas", depth.shape)

    stereo = render_stereogram(depth, pattern, s_max=S_MAX, s_min=S_MIN)
    stereo.save(f"{OUT_DIR}/stereogram_coffee_posterized_final.png")

    arr = np.asarray(stereo.convert("L"))
    bg_lag, bg_score = autocorrelation_period(arr[10, :])
    print(f"background period ~{bg_lag}px (expect ~{S_MAX}) score={bg_score:.2f}")

    mask = depth > 0.001
    rows = np.where(mask.any(axis=1))[0]
    cols = np.where(mask.any(axis=0))[0]
    r0, r1 = max(rows.min() - 200, 0), min(rows.max() + 200, depth.shape[0])
    c0, c1 = max(cols.min() - 200, 0), min(cols.max() + 200, depth.shape[1])
    crop = stereo.crop((c0, r1 - (r1 - r0), c1, r1)) if False else stereo.crop((c0, r0, c1, r1))
    crop.save(f"{OUT_DIR}/coffee_posterized_closeup.png")

    stereo.resize((stereo.width // 6, stereo.height // 6), Image.LANCZOS).save(
        f"{OUT_DIR}/stereogram_coffee_posterized_final_preview.png")
    print("saved", stereo.size, "crop", crop.size)
