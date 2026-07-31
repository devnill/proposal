"""
Chunk 2: encode the Enterprise-D depth map into the finished cover-art
pattern using the continuous phase-accumulation autostereogram algorithm
(ported from generate_stereogram.py's render_stereogram).

Inputs:
  - pattern_tile_full.png: periodic TILE_PX x POSTER_H pattern tile (see
    build_stereogram_pattern.py for why this has to be a separately-built
    periodic tile rather than a crop of the finished poster).
  - enterprise.png: Blender render of the ship, 1920x1080, grayscale, used
    directly as a depth map (0 = far/background, 255 = nearest/pops out).

The depth map's aspect (16:9) doesn't match the poster canvas (4:3, from
the 24x18in print size), and Blender isn't available in this sandbox to
re-render it at the correct aspect. Fit-by-width was used (scale to the
canvas width, letterbox top/bottom with flat background depth) rather than
fit-by-height, because fitting by height would make the depth image WIDER
than the canvas and require cropping the ship's port/starboard extremities
(the nacelles) -- fit-by-width preserves the whole ship shape at the cost
of a plain background band top and bottom.
"""
import numpy as np
from PIL import Image

SRC_DIR = "/sessions/compassionate-charming-albattani/mnt/stereogram"
OUT_DIR = "/sessions/compassionate-charming-albattani/mnt/outputs"

POSTER_W, POSTER_H = 7200, 5400
TILE_PX = 600
S_MAX = TILE_PX          # background separation MUST equal the pattern's
                          # true period, or the background will render
                          # visibly distorted/stretched instead of as a
                          # clean undistorted tiling
S_MIN = 440               # nearest-point separation (pop-out amount);
                          # ratio S_MIN/S_MAX ~0.73, matching the original
                          # prototype's proportions


def load_depth_map(path, poster_w, poster_h):
    """Load a Blender depth render, handling 16-bit source data correctly.

    First attempt at this used PIL's `.convert("L")` on a 16-bit ("I;16")
    source image -- that does a naive clip, not a rescale: any 16-bit value
    above 255 gets clamped straight to white. The actual render had real
    depth data up to ~50526 (out of a 16-bit range), so `.convert("L")`
    flattened the entire ship to a uniform 255 and destroyed all of the
    real depth gradient, which is why the first pass looked like a flat
    cardboard cutout. Reading the raw array and rescaling by its own
    dynamic range (instead of converting to 8-bit first) preserves it."""
    depth_raw = Image.open(path)
    raw = np.asarray(depth_raw)
    dh, dw = raw.shape[:2]

    if raw.dtype != np.uint8:
        raw = raw.astype(np.float32)
        # Background pixels are true zero (0 = "infinitely far", per the
        # render's own convention); use the max value actually present to
        # normalize so the full [0, 1] depth range is used for whatever
        # closest distance the scene actually contains, rather than
        # dividing by the theoretical 65535 ceiling and compressing
        # everything toward the dim end.
        vmax = raw.max()
        depth_arr = np.clip(raw / max(vmax, 1.0), 0, 1)
    else:
        depth_arr = np.asarray(depth_raw.convert("L"), dtype=np.float32) / 255.0

    if (dw, dh) == (poster_w, poster_h):
        return depth_arr

    # Fallback: fit by width and letterbox top/bottom (see module docstring
    # for why not fit-by-height) -- used only if a differently-sized/aspect
    # depth source is supplied.
    depth_img = Image.fromarray((depth_arr * 255).astype(np.uint8))
    new_w = poster_w
    new_h = round(dh * (new_w / dw))
    depth_resized = depth_img.resize((new_w, new_h), Image.LANCZOS)
    depth_arr = np.asarray(depth_resized, dtype=np.float32) / 255.0

    canvas = np.zeros((poster_h, poster_w), dtype=np.float32)
    top = (poster_h - new_h) // 2
    canvas[top:top + new_h, :] = depth_arr
    return canvas


def render_stereogram(depth, pattern_img, s_max=S_MAX, s_min=S_MIN, chunk_rows=400):
    """Continuous 'phase accumulation' stereogram: for each row, a texture
    x-coordinate accumulates at rate (pattern_width / local_separation) per
    output pixel. At the far plane the rate is 1 (undistorted tiling);
    where depth pulls the separation smaller, the coordinate advances
    faster, smoothly compressing the same tile content into fewer pixels.

    Processed in horizontal row-chunks rather than as one giant (h, w, 3)
    vectorized operation -- at full 7200x5400 print resolution, the
    intermediate float32 (h, w, 3) arrays (p0, p1, out) are each ~445MB, and
    several of them plus half a dozen (h, w) intermediates (sep, rate,
    texcoord, col, col0, col1) need to be alive at once. That combination
    exceeded the sandbox's memory budget and was killed outright (exit 137,
    OOM) on the first attempt at full resolution. Each row is fully
    independent (the cumsum is per-row, along columns only), so chunking by
    rows is exact -- not an approximation -- and bounds peak memory to
    roughly chunk_rows/h of the original regardless of total image size.

    Occlusion-aware background correction: plain cumulative phase
    accumulation has no concept of occlusion -- a background pixel (d=0)
    appearing anywhere to the right of a foreground feature earlier in the
    same row inherits that feature's accumulated extra phase, so it no
    longer matches x mod pw the way "clean" background does. This is
    invisible when background only ever appears in isolation, but it's a
    real problem for an enclosed hole in a foreground shape (e.g. the gap
    inside a mug handle's loop) -- the hole's true content should be
    revealed background, phase-identical to the background everywhere else
    in the image, but instead it renders as a merely similar-looking patch
    shifted out of phase, reading as a shaded dip rather than a clean
    see-through cutout. Fixed by forcing any background pixel to always
    sample at (column index mod pattern width) directly, ignoring whatever
    phase the running cumsum drifted to. This is a simplified, fully
    vectorizable stand-in for general occlusion resolution (the classic
    algorithm's full form needs per-pixel visibility tests that don't
    vectorize cheaply) -- it doesn't handle foreground-over-foreground
    occlusion, but that's not a case any of these depth maps produce, and
    it exactly fixes the dominant real case: foreground revealing/framing
    background, including through a hole."""
    h, w = depth.shape
    pat = np.asarray(pattern_img.convert("RGB"), dtype=np.float32)
    ph, pw, _ = pat.shape
    x_idx = np.arange(w)

    out = np.empty((h, w, 3), dtype=np.uint8)
    for y0 in range(0, h, chunk_rows):
        y1 = min(y0 + chunk_rows, h)
        d_chunk = depth[y0:y1]

        sep = s_max - d_chunk * (s_max - s_min)
        sep = np.clip(sep, s_min, s_max)
        rate = pw / sep

        texcoord = np.cumsum(rate, axis=1) - rate[:, :1]
        col = np.mod(texcoord, pw)
        col = np.where(d_chunk <= 0.0, np.mod(x_idx[None, :], pw), col)
        del sep, rate, texcoord

        col0 = np.floor(col).astype(np.int64)
        col1 = (col0 + 1) % pw
        frac = (col - col0)[..., None]
        del col

        rows_idx = ((np.arange(y0, y1) % ph)[:, None])
        rows_idx = np.broadcast_to(rows_idx, (y1 - y0, w))

        p0 = pat[rows_idx, col0]
        p1 = pat[rows_idx, col1]
        chunk_out = p0 * (1 - frac) + p1 * frac
        del col0, col1, frac, p0, p1

        out[y0:y1] = np.clip(chunk_out, 0, 255).astype(np.uint8)
        del chunk_out

    return Image.fromarray(out)


def autocorrelation_period(gray_row, max_lag=800, min_lag=200):
    row = gray_row.astype(np.float64)
    row -= row.mean()
    best_lag, best_score = 0, -1e18
    for lag in range(min_lag, max_lag):
        a, b = row[:-lag], row[lag:]
        denom = np.linalg.norm(a) * np.linalg.norm(b) + 1e-9
        score = np.dot(a, b) / denom
        if score > best_score:
            best_score, best_lag = score, lag
    return best_lag, best_score


if __name__ == "__main__":
    pattern = Image.open(f"{OUT_DIR}/pattern_tile_full.png").convert("RGB")
    print("pattern size", pattern.size)

    # Full-precision float32 depth extracted directly from the EXR's raw Z
    # pass (see build_depth_from_exr.py) -- no 8/16-bit quantization step
    # anywhere in this path, unlike the PNG-based loader below.
    depth = np.load(f"{OUT_DIR}/enterprise_depth_from_exr.npy")
    Image.fromarray((depth * 255).astype(np.uint8)).save(f"{OUT_DIR}/depthmap_enterprise_v2_full.png")
    print("depth canvas", depth.shape, "nonzero rows",
          np.where(depth.max(axis=1) > 0)[0].min(), "-", np.where(depth.max(axis=1) > 0)[0].max())

    stereo = render_stereogram(depth, pattern)
    stereo.save(f"{OUT_DIR}/stereogram_enterprise_v2_full.png")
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
