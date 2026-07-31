# Viewing the stereograms

Both images use the "parallel viewing" method (the common one for these):

1. Hold the image at arm's length, at eye level.
2. Relax your eyes as if looking at something far behind the screen, rather than focusing on the paper/screen itself. Don't cross your eyes.
3. The repeating badges will appear to double, then merge into a single row. When they merge and lock in, hold that focus.
4. The hidden shape should rise out of the background after a few seconds. Slowly move the image closer/farther if it doesn't lock in right away.

Files:

- `stereogram_enterprise_d.png` - hidden image: simplified Enterprise-D silhouette
- `stereogram_marry_me.png` - hidden image: "MARRY ME?" text
- `cover_art_tile.png` - the single repeating tile used as the visible cover art (an original Starfleet-delta-style badge, not a traced copy of the trademarked insignia)
- `depthmap_enterprise.png`, `depthmap_marryme.png` - the underlying depth maps, for reference/debugging
- `generate_stereogram.py` - the generator script, so you can swap in your own depth maps or cover art and re-run it

## Notes

- Depth maps are grayscale images: white = pops out toward you, black = background. The ship/text relief is now built as real distance-transform "domes" (rounded 3D bevels), not flat cutouts. You can edit `generate_stereogram.py` (functions `make_enterprise_depthmap` and `make_text_depthmap`) or drop in your own depth map image to change the hidden picture.
- The cover art is now a procedural nebula/cloud texture (`make_cover_pattern()`), built from many random sine waves summed together (like Perlin/value noise) so it's exactly periodic and tiles seamlessly, colorized with a deep-space palette plus star specks and grain noise -- closer to the "mostly looks like noise" texture real magic-eye posters use than a discrete icon. Tweak `_fourier_noise()`'s `n_modes`/`beta` or the palette `stops` for a different look.
- I could not fetch real Star Trek photos/3D renders from the internet -- this sandbox's network only allows software package registries (github.com, pypi, npm), not image hosts. If you want to use an actual photo/render (e.g. of the physical Enterprise-D studio model, or a real combadge), drop the image file in this folder and I can turn it into a proper depth map / cover-art tile from it.
- If the hidden shape is still hard to find, try printing the image larger, or view it on a bigger screen -- more repeats of the pattern across the width makes fusion easier.
