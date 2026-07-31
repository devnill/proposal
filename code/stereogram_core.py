"""Core autostereogram renderer: symmetric constraint-satisfaction
(Thimbleby-Inglis-Witty, "Displaying 3D Images: Algorithms for Single-Image
Random-Dot Stereograms", 1994), replacing the old phase-accumulation
renderer (generate_stereogram_v2.render_stereogram).

Why the change (see STEREOGRAM_PLAN.md for the full diagnosis): phase
accumulation accumulates distortion left-to-right (rightward smears past
every foreground feature) and squeezes pattern texture on foreground
(~27% compression at the old S_MIN/S_MAX). The symmetric algorithm instead
links pixel PAIRS (x - s/2, x + s/2) per row and copies exact pattern
pixels -- distortion is distributed evenly around features, occlusion is
handled generally, and the pattern is never resampled, which is where
reference-grade sharpness comes from.

Geometry: separation(z) = s_max * 2*(1 - mu*z) / (2 - mu*z), z in [0, 1]
(0 = far plane / background, 1 = nearest). At z=0 separation is exactly
s_max, which MUST equal the pattern strip's period for an undistorted
background tiling. mu ("depth_gain") sets the depth budget:
    mu = 0.30 -> near/far separation ratio 0.824
    mu = 0.25 -> 0.857
    mu = 0.15 -> 0.919
Reference posters read as shallow relief; default mu = 0.25.

All rows are independent, so memory is bounded per-row and the numba
kernel parallelizes across rows.
"""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numba import njit, prange
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class StereoConfig:
    name: str
    width: int
    height: int
    dpi: int
    reps: int            # pattern repeats across the width; s_max = width // reps
    depth_gain: float    # mu, see module docstring
    oversample: int = 1  # render at N x width then downsample (subpixel disparity)

    @property
    def s_max(self) -> int:
        return self.width // self.reps

    def describe(self) -> str:
        near = 2 * (1 - self.depth_gain) / (2 - self.depth_gain)
        return (f"[{self.name}] {self.width}x{self.height}@{self.dpi}dpi "
                f"reps={self.reps} s_max={self.s_max}px "
                f"({self.s_max / self.dpi:.2f}in) mu={self.depth_gain} "
                f"near/far={near:.3f} oversample={self.oversample}")


# Print: 24x18in @ 300dpi. reps=15 -> s_max=480px (1.6in) as a starting
# point; the proof loop tunes reps/depth_gain (references show ~15-20
# repeats across the width).
PRINT = StereoConfig("print", 7200, 5400, 300, reps=15, depth_gain=0.25)
# Screen proof: exact 1/4 downscale of print so the proof is a trustworthy
# proxy (same reps -> same visual structure), 2x oversample to keep
# disparity quantization subpixel at the smaller period.
SCREEN = StereoConfig("screen", 1800, 1350, 75, reps=15, depth_gain=0.25,
                      oversample=2)

PRESETS = {c.name: c for c in (PRINT, SCREEN)}


@njit(cache=True)
def _render_row(depth_row, same, s_max, mu):
    """TIW constraint pass for one row: fill `same` so that same[x] is the
    index of a pixel constrained to share x's color (union toward the
    smaller index). Includes the geometric hidden-surface check."""
    w = depth_row.shape[0]
    for x in range(w):
        same[x] = x
    for x in range(w):
        z = depth_row[x]
        s = s_max * 2.0 * (1.0 - mu * z) / (2.0 - mu * z)
        si = int(round(s))
        left = x - si // 2
        right = left + si
        if left < 0 or right >= w:
            continue
        # Hidden-surface: the pair is only linked if no nearer surface
        # blocks either eye's ray. Walk outward; zt is the depth a surface
        # would need to occlude at offset t (TIW eq., adapted to our
        # separation formula).
        visible = True
        t = 1
        while True:
            zt = z + 2.0 * (2.0 - mu * z) * t / (mu * s_max)
            if zt >= 1.0:
                break
            if x - t < 0 or x + t >= w:
                break
            if depth_row[x - t] > zt or depth_row[x + t] > zt:
                visible = False
                break
            t += 1
        if not visible:
            continue
        # Union: resolve chains so both endpoints share one root.
        l = left
        r = right
        while same[l] != l:
            l = same[l]
        while same[r] != r:
            r = same[r]
        if l == r:
            continue
        if l < r:
            same[r] = l
        else:
            same[l] = r
        # Path-compress the original endpoints for speed.
        root = l if l < r else r
        same[left] = root
        same[right] = root


def render_stereogram(depth: np.ndarray, pattern: Image.Image,
                      cfg: StereoConfig) -> Image.Image:
    """Render an autostereogram.

    depth: float array (h, w), 0 = far plane, 1 = nearest. Must already be
      at cfg.width x cfg.height (see depth_prep.py).
    pattern: RGB strip, width exactly cfg.s_max. Ideally full cfg.height
      tall (tiled vertically via y mod height otherwise).

    Oversampling: rendered at cfg.oversample * width with the pattern
    upscaled to match, then box-downsampled. This turns integer-pixel
    disparity quantization into subpixel steps -- matters at small s_max
    (screen proofs), harmless at print scale.
    """
    h, w = depth.shape
    if (w, h) != (cfg.width, cfg.height):
        raise ValueError(f"depth is {w}x{h}, config wants {cfg.width}x{cfg.height}")
    pat = np.asarray(pattern.convert("RGB"), dtype=np.uint8)
    ph, pw, _ = pat.shape
    if pw != cfg.s_max:
        raise ValueError(f"pattern width {pw} != s_max {cfg.s_max}; the "
                         "background only tiles cleanly when they match")

    os_ = max(1, int(cfg.oversample))
    if os_ > 1:
        w_r = w * os_
        # Depth: linear interp along x (repeat each value os_ times is
        # fine too, but interp avoids staircasing the silhouette).
        xs = np.linspace(0, w - 1, w_r, dtype=np.float32)
        x0 = np.floor(xs).astype(np.int64)
        x1 = np.minimum(x0 + 1, w - 1)
        f = xs - x0
        depth_r = depth[:, x0] * (1 - f) + depth[:, x1] * f
        pat_r = np.asarray(
            Image.fromarray(pat).resize((pw * os_, ph), Image.LANCZOS),
            dtype=np.uint8)
        s_max_r = cfg.s_max * os_
    else:
        w_r, depth_r, pat_r, s_max_r = w, depth, pat, cfg.s_max

    depth_r = np.ascontiguousarray(depth_r, dtype=np.float32)
    out_cols = np.empty((h, w_r), dtype=np.int64)
    _render_rows(depth_r, pat_r.shape[1], s_max_r, float(cfg.depth_gain),
                 out_cols)

    rows = (np.arange(h) % pat_r.shape[0])[:, None]
    out = pat_r[np.broadcast_to(rows, (h, w_r)), out_cols]

    img = Image.fromarray(out)
    if os_ > 1:
        img = img.resize((w, h), Image.BOX)
    return img


@njit(parallel=True, cache=True)
def _render_rows(depth, pat_idx_w, s_max, mu, out_cols):
    """For every row, produce out_cols[y, x] = pattern column index each
    output pixel copies from. Free pixels (unconstrained) sample
    pattern[x mod pw]; since background separation == pw, background links
    are automatically consistent with that assignment (exact tiling)."""
    h, w = depth.shape
    for y in prange(h):
        same = np.empty(w, dtype=np.int64)
        _render_row(depth[y], same, s_max, mu)
        # Resolve right-to-left: roots get pattern columns, others copy.
        for x in range(w):
            r = x
            while same[r] != r:
                r = same[r]
            out_cols[y, x] = r % pat_idx_w
