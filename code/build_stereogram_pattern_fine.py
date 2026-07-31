"""
A second, FINER periodic pattern tile for text-scale stereogram features.

Measured the actual "MARRY ME?" letter stroke widths in the flat depth map:
only ~120-150px at full 7200x5400 resolution -- much narrower than the
600px tile period built for the Enterprise-D piece (chosen for a silhouette
spanning thousands of pixels). A stroke narrower than the pattern's own
repeat period doesn't carry enough independent texture across its width for
the eyes to register a distinct local shift; real Magic Eye posters use
fine, small-scale texture precisely so narrow depth features (like text)
still read clearly. Our cover art's very deliberately "discernible form"
macro nebula structure (a whole design goal of the earlier chunk) works
against that when applied at 600px scale to 120px-wide strokes -- the
letter is smaller than one macro nebula feature, so there's nothing
local for the eye to lock onto.

Fix: rebuild the same pipeline at a much smaller TILE_PX (150 instead of
600). Every structure-scale parameter in build_cover_art_v3.py (hi_radius,
star density placement, etc.) is expressed as a fraction of tile_px, so
shrinking the tile automatically shrinks the nebula structure scale to
match -- same source photos and palette, finer texture appropriate for
text-sized features.
"""
import sys
import gc

sys.argv = [sys.argv[0], "--full"]
import numpy as np
from PIL import Image
import build_cover_art_v3 as m

OUT_DIR = m.OUT_DIR
SRC_DIR = m.SRC_DIR
POSTER_H = m.POSTER_H

TILE_PX = 150  # much finer than the 600px ship pattern


if __name__ == "__main__":
    wash_sources = [
        f"{SRC_DIR}/nasa_pillars_of_creation.jpg",
        f"{SRC_DIR}/nasa_eagle_nebula_wise.jpg",
        f"{SRC_DIR}/nasa_mountains_of_creation.jpg",
        f"{SRC_DIR}/nasa_four_famous_nebulae.jpg",
    ]
    wash = m.color_wash(wash_sources, TILE_PX, POSTER_H)

    panel_paths = m._slice_composite_panels(f"{SRC_DIR}/nasa_four_famous_nebulae.jpg", 4)
    detail_sources = [
        f"{SRC_DIR}/nasa_pillars_of_creation.jpg",
        f"{SRC_DIR}/nasa_mountains_of_creation.jpg",
    ] + panel_paths
    detail_strip = m.build_detail_strip(detail_sources, TILE_PX, POSTER_H)

    stars = m.add_star_speckle((POSTER_H, TILE_PX), seed=3, density=0.05, radius=0.7 * m.RES_SCALE)
    detail_strip = detail_strip + stars[..., None] * np.array([1.0, 0.97, 0.85]) * 0.6
    del stars

    detail_full = detail_strip
    del detail_strip

    density_field = m.smooth_noise_field(TILE_PX, POSTER_H, seed=99, down=7, blur_frac=0.22)
    density_field = 0.65 + density_field * 0.7
    np.multiply(detail_full, density_field[..., None], out=detail_full)
    del density_field

    np.add(wash, detail_full, out=wash)
    del detail_full
    final = wash
    del wash
    gc.collect()

    hue_field = m.smooth_noise_field(TILE_PX, POSTER_H, seed=42, down=5, blur_frac=0.20)
    final = m.duotone_recolor(final, hue_field)
    del hue_field
    final = final.astype(np.uint8)

    Image.fromarray(final).save(f"{OUT_DIR}/pattern_tile_fine_full.png")
    print("saved fine pattern tile", final.shape)

    arr = final.astype(np.float32)
    wrap_diff = np.abs(arr[:, 0] - arr[:, -1]).mean()
    interior_diffs = np.abs(np.diff(arr[:, ::11], axis=1)).mean()
    print(f"wrap-around diff: {wrap_diff:.2f}  typical interior diff: {interior_diffs:.2f}")
