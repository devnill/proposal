"""
Build a periodic pattern TILE for the autostereogram encoder, reusing the
exact look developed in build_cover_art_v3.py.

Why this can't just be a crop of cover_art_v3_full.png:
Autostereograms work by repeating a horizontally-periodic base pattern and
locally compressing/expanding it according to depth -- the illusion
literally depends on exact period repetition. cover_art_v3_full.png's
DETAIL layer (nebula structure + speckle) is genuinely periodic every
TILE_PX columns, but the color WASH and the hue/density envelope fields are
computed across the full POSTER_W (7200px) canvas as slow, non-periodic
gradients -- that's what gave the finished poster its "drifts gently across
the whole 24 inches" look. Cropping any single TILE_PX-wide slice of the
final image would NOT reproduce correctly when tiled by the stereogram
algorithm, because each of the 12 repeats in the real poster has slightly
different wash/hue/density values baked in.

Fix: rebuild the same pipeline (detail strip, speckle, wash, hue/density
fields, duotone recolor) but compute the wash/hue/density fields at
TILE_PX width instead of POSTER_W -- this keeps the exact same aesthetic
(same source photos, same palette, same processing) while making the
result authentically periodic, since every field involved is now genuinely
TILE_PX-wide. Vertically nothing changes -- the full POSTER_H variation
(from build_detail_strip's independent segments) is preserved either way,
since the stereogram's period only needs to be horizontal.
"""
import sys
import gc

sys.argv = [sys.argv[0], "--full"]  # force build_cover_art_v3's module-level
                                     # constants (POSTER_W/H, TILE_PX, RES_SCALE)
                                     # to resolve to full print resolution
import numpy as np
from PIL import Image
import build_cover_art_v3 as m

OUT_DIR = m.OUT_DIR
SRC_DIR = m.SRC_DIR
TILE_PX = m.TILE_PX
POSTER_H = m.POSTER_H

if __name__ == "__main__":
    wash_sources = [
        f"{SRC_DIR}/nasa_pillars_of_creation.jpg",
        f"{SRC_DIR}/nasa_eagle_nebula_wise.jpg",
        f"{SRC_DIR}/nasa_mountains_of_creation.jpg",
        f"{SRC_DIR}/nasa_four_famous_nebulae.jpg",
    ]
    # Computed at TILE_PX width (not POSTER_W) -- see module docstring.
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

    # detail_strip is already exactly periodic in x (built that way in
    # build_detail_strip/detail_tile), so no further tiling is needed here --
    # this whole array of width TILE_PX IS one period.
    detail_full = detail_strip
    del detail_strip

    density_field = m.smooth_noise_field(TILE_PX, POSTER_H, seed=99, down=7, blur_frac=0.22)
    density_field = 0.65 + density_field * 0.7
    np.multiply(detail_full, density_field[..., None], out=detail_full)
    del density_field

    np.multiply(detail_full, 1.0, out=detail_full)
    np.add(wash, detail_full, out=wash)
    del detail_full
    final = wash
    del wash
    gc.collect()

    hue_field = m.smooth_noise_field(TILE_PX, POSTER_H, seed=42, down=5, blur_frac=0.20)
    final = m.duotone_recolor(final, hue_field)
    del hue_field
    final = final.astype(np.uint8)

    Image.fromarray(final).save(f"{OUT_DIR}/pattern_tile_full.png")
    print("saved pattern tile", final.shape)

    # Quick sanity check: verify horizontal seamlessness by comparing the
    # wrap-around column difference to a typical interior column difference.
    arr = final.astype(np.float32)
    wrap_diff = np.abs(arr[:, 0].astype(np.float32) - arr[:, -1].astype(np.float32)).mean()
    interior_diffs = np.abs(np.diff(arr[:, ::37], axis=1)).mean()
    print(f"wrap-around diff: {wrap_diff:.2f}  typical interior diff: {interior_diffs:.2f}"
          f"  (wrap should be <= interior for a seamless tile)")
