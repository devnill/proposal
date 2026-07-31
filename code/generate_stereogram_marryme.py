"""
Second stereogram: "MARRY ME?" word art, using the same periodic cover-art
pattern tile and the same phase-accumulation renderer as the Enterprise-D
piece (see generate_stereogram_v2.py).

marry_me_depthmap.png (1600x1000) is a genuine depth render -- front letter
faces read near-white/nearest, bevelled sides taper down toward the
background, confirmed by checking actual pixel variance (std ~58, not a
flat mask like the first enterprise.png attempt was). No EXR/relief
reconstruction needed here.

Aspect handling: 1600x1000 is 1.6:1, wider proportionally than the 4:3
(7200x5400) poster canvas -- same situation as the ship depth map. Fit by
width (scale to canvas width, letterbox top/bottom with flat background)
rather than fit by height, since fitting by height would make the image
wider than the canvas and risk cropping letters off the sides.
"""
import numpy as np
from PIL import Image

from generate_stereogram_v2 import render_stereogram, autocorrelation_period, S_MAX, S_MIN, TILE_PX

SRC_DIR = "/sessions/compassionate-charming-albattani/mnt/stereogram"
OUT_DIR = "/sessions/compassionate-charming-albattani/mnt/outputs"

POSTER_W, POSTER_H = 7200, 5400


def load_depth_map_fit_width(path, poster_w, poster_h):
    depth_raw = Image.open(path).convert("L")
    dw, dh = depth_raw.size
    new_w = poster_w
    new_h = round(dh * (new_w / dw))
    depth_resized = depth_raw.resize((new_w, new_h), Image.LANCZOS)
    depth_arr = np.asarray(depth_resized, dtype=np.float32) / 255.0

    canvas = np.zeros((poster_h, poster_w), dtype=np.float32)
    top = (poster_h - new_h) // 2
    canvas[top:top + new_h, :] = depth_arr
    return canvas, top, new_h


if __name__ == "__main__":
    pattern = Image.open(f"{OUT_DIR}/pattern_tile_full.png").convert("RGB")
    print("pattern size", pattern.size)

    # Flat-plateau depth map (see build_flat_text_depthmap.py) -- replaces
    # the earlier slanted-extrusion marry_me_depthmap.png, which was hard
    # to read once encoded because most of each letter's area was a smooth
    # depth RAMP (the receding 3D side faces) rather than a single
    # consistent height. Already built at the exact 7200x5400 canvas
    # resolution/aspect, so no letterbox fitting needed here.
    depth = np.asarray(Image.open(f"{OUT_DIR}/depthmap_marryme_flat_full.png"), dtype=np.float32) / 255.0
    print("depth canvas", depth.shape)
    Image.fromarray((depth * 255).astype(np.uint8)).save(f"{OUT_DIR}/depthmap_marryme_v2_full.png")

    stereo = render_stereogram(depth, pattern, s_max=S_MAX, s_min=S_MIN)
    stereo.save(f"{OUT_DIR}/stereogram_marryme_v2_full.png")
    print("saved stereogram", stereo.size)

    arr = np.asarray(stereo.convert("L"))
    bg_row = arr[10, :]
    bg_lag, bg_score = autocorrelation_period(bg_row)

    fg_rows_idx = np.where(depth.max(axis=1) > 0.5)[0]
    if len(fg_rows_idx):
        fg_y = fg_rows_idx[len(fg_rows_idx) // 2]
        fg_row_depth = depth[fg_y, :]
        fg_cols = np.where(fg_row_depth > 0.5)[0]
        fg_lag, fg_score = (None, None)
        if len(fg_cols) > 100:
            seg = arr[fg_y, fg_cols[0]:fg_cols[-1]]
            if len(seg) > 500:
                fg_lag, fg_score = autocorrelation_period(seg)
        print(f"background period ~{bg_lag}px (expect ~{S_MAX}), "
              f"foreground period ~{fg_lag}px (expect ~{S_MIN}) "
              f"scores bg={bg_score:.2f} fg={fg_score}")
