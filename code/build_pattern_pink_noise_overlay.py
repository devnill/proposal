"""
Add a fine-grained pink-noise (1/f spectrum) texture layer on top of the
existing 600px cover-art pattern tile, to improve autostereogram legibility
for small/high-resolution depth features (letters) WITHOUT changing the
pattern's macro scale -- keeping the ship and text posters visually
consistent (same tile period, same nebula imagery/palette).

Rationale (see research notes / PLAN.md): Yankelevsky et al. 2015
("Depth Perception in Autostereograms: 1/f-Noise is Best", confirming the
Bruckstein-Onn-Richardson theoretical model) experimentally showed that
autostereogram legibility of high-resolution detail (their test case was
literally letters superimposed on a smooth background) depends heavily on
the *spectral content* of the base pattern, not just its tile period:
- Smooth/coarse ("brown noise", beta=2) patterns are SIGNIFICANTLY worse
  at letter identification -- both slower and less accurate.
- White noise (beta=0) is fast to lock onto the WRONG (planar) match and
  slow to escape it, hurting response time even though accuracy is ok.
- Pink noise (beta=1) gives the best balance: sharp match ridges (like
  white noise) but with basins of attraction wide enough to lock into the
  correct depth easily (like smoother noise) -- optimal across scales.

Our cover art's dominant content is large-scale nebula structure (a
deliberate design goal from the earlier chunk) which behaves like a
smooth/low-beta-unfriendly texture at the fine spatial scales relevant to
individual letter strokes -- fine independent texture simply isn't present
there at a small enough scale for local stereo matching, regardless of
overall tile period. This matches what we saw: enlarging the letters
substantially helped, but the letters still don't leap out cleanly.

Fix: synthesize a tileable 1/f (pink) noise patch via FFT-domain amplitude
shaping (dividing white noise's Fourier amplitude spectrum by f^(beta/2)
and zeroing the DC term) -- this is EXACTLY periodic in both directions
because it's built directly from a circular FFT, no seam-matching needed.
Blend it additively at low amplitude onto the existing pattern so the
recognizable nebula imagery and overall look are preserved, while local
areas gain the fine-scale derivative structure the matching function
needs.
"""
import numpy as np
from PIL import Image

OUT_DIR = "/sessions/compassionate-charming-albattani/mnt/outputs"

TILE_PX = 600
POSTER_H = 5400
PATCH_H = 1080  # divides POSTER_H exactly (5 repeats) -- large enough patch
                 # that the vertical repeat of unstructured grain is not
                 # perceptible as "tiling" the way structured imagery would be
BETA = 1.0       # pink noise
AMPLITUDE = 26.0  # added/subtracted grain magnitude, out of 255 -- enough to
                   # give real local derivative structure without visibly
                   # changing the cover art's overall appearance


def make_pink_noise_patch(h, w, beta, seed):
    rng = np.random.default_rng(seed)
    noise = rng.normal(size=(h, w))
    F = np.fft.fft2(noise)
    fy = np.fft.fftfreq(h)[:, None]
    fx = np.fft.fftfreq(w)[None, :]
    f = np.sqrt(fy**2 + fx**2)
    f[0, 0] = 1.0
    scale = 1.0 / np.power(f, beta / 2.0)
    scale[0, 0] = 0.0  # zero DC -> zero mean, exactly periodic both axes
    F *= scale
    out = np.fft.ifft2(F).real
    out = (out - out.mean()) / (out.std() + 1e-8)
    return out


if __name__ == "__main__":
    pattern = np.asarray(Image.open(f"{OUT_DIR}/pattern_tile_full.png").convert("RGB"), dtype=np.float32)
    print("base pattern", pattern.shape)

    patch = make_pink_noise_patch(PATCH_H, TILE_PX, BETA, seed=7)
    grain = np.tile(patch, (POSTER_H // PATCH_H, 1)).astype(np.float32)

    textured = pattern + grain[..., None] * AMPLITUDE
    textured = np.clip(textured, 0, 255).astype(np.uint8)

    Image.fromarray(textured).save(f"{OUT_DIR}/pattern_tile_textured_full.png")
    print("saved textured pattern", textured.shape)

    arr = textured.astype(np.float32)
    wrap_diff = np.abs(arr[:, 0] - arr[:, -1]).mean()
    interior_diff = np.abs(np.diff(arr[:, ::11], axis=1)).mean()
    print(f"wrap-around diff: {wrap_diff:.2f}  typical interior diff: {interior_diff:.2f}")
