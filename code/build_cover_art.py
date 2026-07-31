"""
Chunk 1: foreground cover-art only (no stereogram encoding yet).

Blends several real NASA/Hubble/Spitzer nebula photos into a single strip
with feathered transitions between sources, then makes that whole strip tile
seamlessly left-to-right using the classic "offset + blend" technique (shift
by half width so the original seam lands in the middle, then cross-fade that
seam against a mirrored copy so there's no hard edge). The result is tiled
several times so hard seams (or their absence) are easy to judge.
"""
import numpy as np
from PIL import Image, ImageOps

SRC_DIR = "/sessions/compassionate-charming-albattani/mnt/stereogram"
OUT_DIR = "/sessions/compassionate-charming-albattani/mnt/outputs"

import sys
SCALE = 4 if "--full" in sys.argv else 1
TILE_H = 1350 * SCALE      # 5400 = full 18in @ 300dpi poster height
SEG_W = 420 * SCALE        # width of each source image's segment before feathering
FEATHER = 160 * SCALE      # crossfade width between adjacent segments, px
SEAM_BAND = 200 * SCALE    # width of the wrap-seam crossfade band, px
DTYPE = np.float32


def load_segment(path, crop_box=None):
    img = Image.open(path).convert("RGB")
    if crop_box:
        img = img.crop(crop_box)
    img = ImageOps.exif_transpose(img)
    w, h = img.size
    scale = TILE_H / h
    new_w = max(1, round(w * scale))
    img = img.resize((new_w, TILE_H), Image.LANCZOS)
    # center-crop to SEG_W (+ feather margin so we have overlap material)
    seg_target = SEG_W + FEATHER
    if new_w < seg_target:
        # not wide enough -- just use what we have, will be handled by caller
        return np.asarray(img, dtype=DTYPE)
    left = (new_w - seg_target) // 2
    img = img.crop((left, 0, left + seg_target, TILE_H))
    return np.asarray(img, dtype=DTYPE)


def normalize_luminance(arr, target_mean=105.0):
    mean = arr.mean()
    gain = target_mean / max(mean, 1e-6)
    gain = np.clip(gain, 0.6, 1.8)
    return np.clip(arr * gain, 0, 255)


def harmonize_colors(segments, strength=0.55):
    """Pull each segment's per-channel average toward the group's shared
    average, so wildly different color casts (red nebula next to blue nebula)
    don't read as a hard jump -- while `strength` < 1 keeps some of each
    photo's own character."""
    means = np.array([[s[..., c].mean() for c in range(3)] for s in segments])
    target = means.mean(axis=0)
    out = []
    for s, m in zip(segments, means):
        gain = (target * strength + m * (1 - strength)) / np.maximum(m, 1e-6)
        gain = np.clip(gain, 0.7, 1.4)
        out.append(np.clip(s * gain[None, None, :], 0, 255))
    return out


def feather_join(segments, feather):
    """Concatenate segments left-to-right, cross-fading `feather` px at each
    junction so there's no hard cut between different source photos."""
    h = segments[0].shape[0]
    total_w = sum(s.shape[1] for s in segments) - feather * (len(segments) - 1)
    out = np.zeros((h, total_w, 3), dtype=DTYPE)
    x = 0
    for i, seg in enumerate(segments):
        w = seg.shape[1]
        if i == 0:
            out[:, x:x + w] = seg
            x += w - feather
        else:
            ramp = np.linspace(0, 1, feather)[None, :, None]
            out[:, x:x + feather] = out[:, x:x + feather] * (1 - ramp) + seg[:, :feather] * ramp
            out[:, x + feather:x + w] = seg[:, feather:]
            x += w - feather
    return out[:, :x + feather] if False else out


def make_seamless_cyclic(strip, head_ref, band):
    """Fade the strip's tail into a copy of the real content that starts the
    strip (head_ref), using an eased ramp. Because the strip already begins
    with head_ref's own untouched pixels, this makes the tail flow into
    exactly what the next repeat of the tile starts with -- a true cyclic
    match using genuine photo content on both sides, instead of a mirror
    reflection (which reads as an obvious kaleidoscope artifact)."""
    out = strip.copy()
    t = np.linspace(0, 1, band)
    ramp = (0.5 - 0.5 * np.cos(t * np.pi))[None, :, None]  # eased 0 -> 1
    out[:, -band:] = strip[:, -band:] * (1 - ramp) + head_ref[:, :band] * ramp
    return out


if __name__ == "__main__":
    pillars = load_segment(f"{SRC_DIR}/nasa_pillars_of_creation.jpg")
    eagle = load_segment(f"{SRC_DIR}/nasa_eagle_nebula_wise.jpg")
    mountains = load_segment(f"{SRC_DIR}/nasa_mountains_of_creation.jpg")
    # crop one clean panel out of the 4-panel composite (avoid the white divider lines)
    four_panel = load_segment(f"{SRC_DIR}/nasa_four_famous_nebulae.jpg", crop_box=(1230, 0, 2370, 2700))

    segs = [normalize_luminance(s) for s in (pillars, eagle, four_panel, mountains)]
    segs = harmonize_colors(segs)
    strip = feather_join(segs, FEATHER)
    seamless = make_seamless_cyclic(strip, segs[0], SEAM_BAND)

    suffix = "_full" if SCALE > 1 else ""
    tile_img = Image.fromarray(np.clip(seamless, 0, 255).astype(np.uint8))
    tile_img.save(f"{OUT_DIR}/cover_art_photo_tile{suffix}.png")

    # proof canvas: tile enough to cover the poster width (7200px at full res)
    # so hard seams (or their absence) are easy to judge
    target_w = 7200 if SCALE > 1 else 4 * seamless.shape[1]
    reps = int(np.ceil(target_w / seamless.shape[1]))
    proof = np.tile(seamless, (1, reps, 1))[:, :target_w]
    Image.fromarray(np.clip(proof, 0, 255).astype(np.uint8)).save(f"{OUT_DIR}/cover_art_photo_proof{suffix}.png")

    print("tile size:", tile_img.size, "proof size:", proof.shape[1], "x", proof.shape[0])
