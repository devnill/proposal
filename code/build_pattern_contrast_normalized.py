"""
Equalize local contrast across the shared cover-art pattern before adding
the pink-noise overlay, to fix an uneven-perceived-depth effect: measured
local luminance contrast (61px window) ranges from std 1.5 (dim/flat voids
between nebula structures) to std 73.5 (bright nebula cores/edges) across
the SAME pattern tile -- a ~50x range. Per the same matching-function model
behind the pink-noise research, regions with sharper local derivatives
("busier" texture) form deeper, more confident matching ridges than flat
regions, so identical encoded depth can *feel* like it pops with different
strength depending on which patch of nebula happens to sit under a given
letter -- this is a texture-contrast artifact, not an error in the depth
encoding itself.

First attempt used CLAHE (contrast-limited adaptive histogram equalization)
on the L channel -- this was the WRONG tool: CLAHE's job is contrast
ENHANCEMENT (it deliberately stretches whatever local variation exists,
even in flat regions, to use the full range), so it made the spread of
local-contrast values across the tile worse, not better (measured local
std range widened from 1.5-73.5 to 2.0-97.5).

What's actually needed is local contrast NORMALIZATION (divisive
normalization): rescale each pixel's deviation from its local mean by
however much is needed to bring the local standard deviation to a common
target value, region by region. This is a different operation from
histogram-based contrast enhancement -- it directly equalizes local energy
rather than just redistributing intensity values within a fixed window.

Local mean/std are computed via box filters, then applied per-channel
using a single shared scale factor (derived from luminance) so hue/color
ratios are preserved while overall local contrast is flattened.

Box filters need circular context to preserve exact horizontal
periodicity at the tile's wrap seam (same reasoning as before): tile the
pattern 3x horizontally, compute mean/std/normalize on that, then crop the
middle 600px section, whose neighborhood on both sides is genuine
(wrapped) pattern content rather than a clamped edge.
"""
import numpy as np
import cv2
from PIL import Image

OUT_DIR = "/sessions/compassionate-charming-albattani/mnt/outputs"

TILE_PX = 600
POSTER_H = 5400
PATCH_H = 1080
BETA = 1.0
AMPLITUDE = 26.0

NORM_WINDOW = 121    # box-filter window (px) for local mean/std estimation
TARGET_STD = 22.0    # local std every region gets normalized toward
MAX_GAIN = 4.0        # cap the normalization gain so near-flat (std~0)
                      # regions don't get amplified into pure noise


def make_pink_noise_patch(h, w, beta, seed):
    rng = np.random.default_rng(seed)
    noise = rng.normal(size=(h, w))
    F = np.fft.fft2(noise)
    fy = np.fft.fftfreq(h)[:, None]
    fx = np.fft.fftfreq(w)[None, :]
    f = np.sqrt(fy**2 + fx**2)
    f[0, 0] = 1.0
    scale = 1.0 / np.power(f, beta / 2.0)
    scale[0, 0] = 0.0
    F *= scale
    out = np.fft.ifft2(F).real
    out = (out - out.mean()) / (out.std() + 1e-8)
    return out


if __name__ == "__main__":
    pattern = np.asarray(Image.open(f"{OUT_DIR}/pattern_tile_full.png").convert("RGB"), dtype=np.uint8)
    print("base pattern", pattern.shape)

    # tile 3x horizontally so box filters see genuine neighbor content at
    # what will become the wrap seam, not a clamped edge
    padded = np.tile(pattern, (1, 3, 1)).astype(np.float32)
    gray = padded.mean(axis=2)

    k = NORM_WINDOW
    local_mean = cv2.boxFilter(gray, -1, (k, k))
    local_meansq = cv2.boxFilter(gray * gray, -1, (k, k))
    local_std = np.sqrt(np.clip(local_meansq - local_mean * local_mean, 0, None))

    gain = TARGET_STD / (local_std + 3.0)   # +3 floor avoids exploding gain
                                              # in near-flat regions
    gain = np.clip(gain, 0, MAX_GAIN)

    # apply the SAME per-pixel gain to every channel (derived from
    # luminance), scaling each pixel's deviation from ITS channel's own
    # local mean -- preserves hue/color ratios while equalizing overall
    # local contrast energy
    normalized_padded = np.empty_like(padded)
    for c in range(3):
        chan = padded[:, :, c]
        chan_mean = cv2.boxFilter(chan, -1, (k, k))
        normalized_padded[:, :, c] = chan_mean + (chan - chan_mean) * gain

    normalized_padded = np.clip(normalized_padded, 0, 255)
    normalized = normalized_padded[:, TILE_PX:2 * TILE_PX, :].astype(np.float32)
    print("normalized center crop", normalized.shape)

    # verify contrast was actually flattened
    gray = normalized.mean(axis=2)
    k = 61
    mean = cv2.boxFilter(gray, -1, (k, k))
    meansq = cv2.boxFilter(gray * gray, -1, (k, k))
    local_std = np.sqrt(np.clip(meansq - mean * mean, 0, None))
    print(f"post-CLAHE local-contrast std range: min {local_std.min():.2f} max {local_std.max():.2f} mean {local_std.mean():.2f}")

    # re-add the same pink-noise texture overlay as before
    patch = make_pink_noise_patch(PATCH_H, TILE_PX, BETA, seed=7)
    grain = np.tile(patch, (POSTER_H // PATCH_H, 1)).astype(np.float32)
    textured = normalized + grain[..., None] * AMPLITUDE
    textured = np.clip(textured, 0, 255).astype(np.uint8)

    Image.fromarray(textured).save(f"{OUT_DIR}/pattern_tile_final.png")
    print("saved pattern_tile_final.png", textured.shape)

    arr = textured.astype(np.float32)
    wrap_diff = np.abs(arr[:, 0] - arr[:, -1]).mean()
    interior_diff = np.abs(np.diff(arr[:, ::11], axis=1)).mean()
    print(f"wrap-around diff: {wrap_diff:.2f}  typical interior diff: {interior_diff:.2f}")

    preview = Image.fromarray(textured).resize((150, 1350), Image.LANCZOS)
    preview.save(f"{OUT_DIR}/pattern_tile_final_preview.png")
