"""
Compress blown-out highlights in the shared cover-art pattern. User
flagged a specific bright blob (located at rows ~2850-3350 of the 600x5400
tile, found by searching for the region with the highest min-channel value
-- a "whiteness" proxy, since the rest of the palette is purple/magenta
with a naturally low green channel) as visually distracting: it's a
genuine nebula-core hot spot from one of the source photos, much brighter
than the surrounding texture, so it reads as a distinct singular feature
rather than camouflage.

This is different from the earlier local-contrast-normalization fix
(which equalized local VARIANCE/std across regions). This targets
absolute peak VALUES: a soft-knee highlight rolloff curve that compresses
anything above a threshold, leaving the rest of the tonal range untouched.
Catches this specific blob and any other similarly blown-out hot spots
elsewhere in the pattern, not just a one-off patch.

Applied as a pointwise remap (same gain to all 3 channels, computed from
luminance, to preserve hue) -- no spatial filtering involved, so no
special handling needed to preserve the tile's horizontal periodicity.
"""
import numpy as np
from PIL import Image

OUT_DIR = "/sessions/compassionate-charming-albattani/mnt/outputs"

KNEE = 140.0     # luminance level where compression starts kicking in
CEILING = 200.0  # asymptotic max output level for the highlight range


def highlight_rolloff(arr, knee=KNEE, ceiling=CEILING):
    lum = arr.mean(axis=2)
    over = lum > knee
    compressed_lum = lum.copy()
    span = ceiling - knee
    excess = np.clip(lum - knee, 0, None)
    compressed_lum[over] = knee + span * np.tanh(excess[over] / span)
    gain = np.ones_like(lum)
    gain[over] = compressed_lum[over] / np.maximum(lum[over], 1e-3)
    return np.clip(arr * gain[..., None], 0, 255)


if __name__ == "__main__":
    pattern = np.asarray(Image.open(f"{OUT_DIR}/pattern_tile_final.png").convert("RGB"), dtype=np.float32)

    before_lum = pattern.mean(axis=2)
    print("before: max luminance", before_lum.max(), "pixels > 200:", (before_lum > 200).sum())

    result = highlight_rolloff(pattern).astype(np.uint8)

    after_lum = result.astype(np.float32).mean(axis=2)
    print("after: max luminance", after_lum.max(), "pixels > 200:", (after_lum > 200).sum())

    Image.fromarray(result).save(f"{OUT_DIR}/pattern_tile_final.png")

    arr = result.astype(np.float32)
    wrap_diff = np.abs(arr[:, 0] - arr[:, -1]).mean()
    print(f"wrap-around diff (periodicity check): {wrap_diff:.2f}")

    Image.fromarray(result).crop((0, 2850, 600, 3350)).save(f"{OUT_DIR}/pattern_streak_fixed.png")
    Image.fromarray(result).resize((150, 1350), Image.LANCZOS).save(f"{OUT_DIR}/pattern_tile_final_preview.png")
