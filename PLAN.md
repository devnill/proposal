# Cover art plan v3 — matching real Magic Eye texture from real photos

## What the references actually do (from close inspection of "Lift Off" 1993
and the "Romulan Encounter" stereogram band)

1. **No mid-frequency content.** There is nothing at the scale of "a
   recognizable shape" (no cloud, no pillar, no blob you could name). Only
   two frequency bands are present: a slow, large-scale color drift, and a
   fast, fine-grained sparkle. Real photos are full of *mid*-frequency
   structure (that's what makes them look like "a photo of something") --
   that's exactly the band we have to remove.
2. **Homogeneous grain.** The fine sparkle is the same size and density
   everywhere in the image. No region is smoother or grainier than another.
3. **Color varies slowly across the whole piece**, not per-repeat. The
   pastel banding in "Lift Off" drifts gradually across the full poster --
   it is NOT tied to the small repeat unit.
4. **The repeat unit is small.** Far smaller than the whole poster -- dozens
   of repeats fit across a real poster's width. Our first two attempts made
   the "tile" almost as wide as the whole canvas (1-4 repeats), which is why
   they showed obvious vertical stripes instead of even texture.

## Root cause of the previous attempt's defect

We built one tile out of 4 *whole photo segments* placed side by side. Two
problems: (a) each segment carried its source photo's own mid-frequency
shapes (recognizable nebula structures), and (b) because the tile nearly
spanned the poster, each segment's color became a wide, distinct vertical
stripe repeating only a few times -- visible banding that doesn't match the
reference's fine, non-directional grain.

## Revised plan

Split the image into the two frequency bands the references actually use,
and build each independently:

- **Low-frequency color wash** (not periodic, spans the *entire* 7200x5400
  canvas once): built by heavily downsampling a real nebula photo (one with
  good color variety across its width) and blowing it back up with strong
  blur. This keeps only broad color regions -- no shapes -- and can drift
  gently across the whole poster the way the reference's pastel bands do.
  Since it varies far slower than the eventual stereogram repeat period, it
  doesn't need to be periodic at all.
- **High-frequency detail tile** (small, e.g. a few hundred px, tiled many
  times both horizontally and vertically): built from a real photo's
  busiest, most star/texture-dense crop (auto-located via Laplacian energy,
  same trick as before), high-pass filtered to keep only fine grain/sparkle
  and discard the mid-frequency shapes, then made seamlessly tileable in
  both axes with the standard offset+blend technique. Because the content is
  now homogeneous statistical texture rather than a distinct photo region,
  the seams should disappear far more easily than when we joined whole photo
  segments.
- **Combine**: color wash (base) + detail tile (tiled across the full
  canvas, screened/added on top) so color regions stay visible *through* the
  sparkle, matching how "Lift Off" reads.

## Iteration 1 result and defects found

Rendered `cover_art_v3.png`. Compared against checklist:

- Grain density: good, uniform.
- **Defect A -- visible lattice/grid artifact.** The manual 2D seam-blend
  (roll + cosine cross-fade per axis, done sequentially) leaves a faint
  repeating diamond/cross pattern at every tile boundary, worst at the
  corners where the two axis blends overlap. Root cause: sequential
  per-axis blending isn't a mathematically exact seamless-tiling method.
  Fix: replace with Moisan's periodic-plus-smooth FFT decomposition, which
  *exactly* removes cross-boundary discontinuity for arbitrary content
  (standard technique for this exact problem).
- **Defect B -- mid-frequency "clumps" still visible, repeating as an
  obvious grid when tiled 8x6 times.** Root cause: the high-pass filter
  (`arr - gaussian_blur(radius=3)`) only removes content finer than ~3px;
  broader star glow / clump structure (tens of px) survives into the
  "detail" layer, so the tile itself still contains a recognizable "thing,"
  and repeating a recognizable thing 48 times reads as an obvious grid. Fix:
  band-pass instead of high-pass -- subtract a *second, larger* blur too
  (difference of Gaussians), explicitly excluding anything coarser than a
  handful of pixels.
- **Defect C -- color wash shows the source photo's 4 panels as distinct
  vertical zones**, not a smooth drift. Root cause: "four famous nebulae" is
  itself a 4-panel composite; even heavy downsampling preserves its 4 broad
  color zones. Fix: downsample much further (fewer samples across the
  width) and/or blend multiple different source photos for the wash so no
  single photo's own structure survives.

## Iteration 2 fixes and result

Three fixes applied, matching the defects found in iteration 1:

- **Fix A (seam artifact):** replaced the manual roll+cosine-blend
  `make_seamless_2d` with `periodic_smooth_decompose`, an exact
  Moisan periodic-plus-smooth FFT decomposition. Verified numerically: the
  wrap-around column difference (16.2 mean) is now *smaller* than the
  typical interior adjacent-column difference (23.4 mean) -- i.e. the seam
  is no more visible than any other join inside the tile. Also fed the
  Gaussian blur steps a padded crop (extra margin) so the blur's own
  border-reflection artifact lands in the discarded margin instead of inside
  the kept tile.
- **Fix B (mid-frequency clumps / recognizable landmarks):** two changes.
  (1) `detail_tile` now does a true band-pass (difference of two Gaussians,
  radii 1.0 and 6) instead of a single high-pass, removing star-glow/clump
  structure. (2) `best_detail_crop` no longer maximizes raw Laplacian energy
  (which prefers sharp macro edges just as much as fine texture) -- it now
  maximizes fine-scale energy *minus* a penalty for mid/macro edge energy,
  steering crops away from strong nebula silhouettes/dust-lane edges that
  were causing ringing artifacts. (3) Biggest fix: even a "clean" band-pass
  crop of a real star photo has only a few dozen genuinely bright points per
  tile, and repeating those 40+ times reads as an obvious grid -- bright
  isolated points are exactly the kind of feature the eye locks onto. Fixed
  by making a dense, wrap-seamless procedural speckle field (density 0.09,
  radius 0.7px, generated with `np.pad(mode="wrap")` before blurring) the
  *dominant* texture layer, with the real-photo band-passed detail folded in
  underneath at 30% weight just to flavor the grain/color -- no single point
  stands out as a landmark anymore.
- **Fix C (wash showing source structure):** blended four sources instead of
  one, and made each source's cover-crop offset randomly per-source instead
  of always centered (nebula photos have their brightest core near their own
  center, so centering every crop stacked those cores into an artificial
  radial "spotlight" -- randomizing the crop offset breaks that up into an
  organic diagonal drift). Also increased blur and reduced the downsample
  sample count for a smoother result.

Result (`cover_art_v3_full.png`, 7200x5400 @ 300dpi, TILE_PX=900): checked at
native resolution -- dense uniform speckle, no recognizable shapes, no
visible tile seam (verified visually at a tile boundary crop and numerically
via the wrap-diff measurement above), and a smooth diagonal color drift
rather than stripes or a centered blob.

## Iteration 3: corrected a mischaracterization of the reference

User feedback on iteration 2: the proof image was "much too detailed and is
just noise" -- homogeneous per-pixel static, whereas the real poster is
"somewhat obviously repeating" with no obvious seam. This was right, and it
meant the "no mid-frequency content" claim in the original plan (top of this
document) was wrong. Re-examined a real 1993 Romulan Encounter poster
close-up: it clearly has visible mid-scale repeating shapes (scalloped/wave
forms), not just a slow color wash plus fine grain. Iteration 2 over-removed
structure trying to avoid a *different* problem (a mechanical dot-grid from
one sparse bright landmark repeating) and threw out the wrong frequency band
to fix it.

Fixes:
- `detail_tile`'s high-pass radius changed from a few px (removes
  everything but per-pixel grain) to ~16% of the tile size (removes only the
  near-DC average, keeps wisps/filaments/curls as real, visible structure).
- Softened only the extreme outlier via a knee/compression on the top of the
  value range, so one freak-bright star doesn't dominate every repeat as an
  obvious landmark, without removing the mid-scale structure around it.
- Fine speckle layer kept, but at lower weight (accent, not dominant).
- Saturation/contrast boost (HSV saturation multiply + contrast + gamma)
  added to push the muted photo-literal color toward the vivid jewel tones
  real Magic Eye art uses -- a separate defect flagged during the first
  comparison-to-reference pass.

Also fixed a scale bug found while validating this iteration: several
pixel-radius parameters (star-speckle radius, band-pass lo_radius) were
fixed in absolute pixels rather than scaled to TILE_PX, so the full-res
(--full, TILE_PX=900) render looked completely different from the preview
(TILE_PX=225) once viewed at the same physical size -- the preview was not a
trustworthy proxy for the actual print. Now these radii scale by
`TILE_PX / 225`, and a full-res render downsampled to preview size now
visually matches the direct preview render.

Also hit and fixed an OOM kill on `--full`: `boost_saturation_contrast` was
allocating several full 7200x5400x3 float32 temporaries (~450MB each) on
top of `wash`/`detail_full`/`final` already alive in the caller, exceeding
the sandbox's ~3.8GB budget. Fixed via in-place numpy ops (`out=`) and
explicit `del` + `gc.collect()` on intermediates as soon as they're no
longer needed.

Also tried, and reverted: mirroring the tile into a 2x2 meta-tile
(checkerboard of flips) to break up the one-landmark-per-repeat grid look.
This looked worse -- strong 4-fold mirror symmetry reads as an obvious
kaleidoscope/mandala, which real Magic Eye posters don't have (they use
plain translation, not mirroring). Reverted in favor of the knee-compression
fix above, which addresses the same root problem without introducing
artificial symmetry.

Remaining open question for the next comparison pass: the current palette
leans toward saturated primary red/green/blue/yellow, whereas the reference
poster's palette is jewel-toned magenta/purple/pink. The repeat shape also
reads as fairly crystalline/geometric (diamond lattice) rather than the
reference's softer flowing scallop/wave motifs. Both are candidates for the
next iteration if the current version isn't close enough.

## Iteration 4: pink/blue palette + subtler (higher-repeat-count) tiling

User asked for two specific changes: match the pinks/blues in the reference
more directly, and make the repeat less obvious by increasing "resolution"
(more, smaller repeats).

- **Palette:** replaced the generic HSV-saturation boost with
  `duotone_recolor`, which maps the combined image's per-pixel VALUE through
  a fixed 6-stop gradient (midnight navy -> deep blue -> blue-violet ->
  magenta -> hot pink -> near-white pink) instead of boosting whatever hue
  the source photo happened to have. A saturation boost on photo-literal
  color was always going to give photo-literal hues (the eagle nebula source
  skews red/green/gold) -- that's why iteration 3 read as saturated primary
  colors instead of the reference's pink/blue jewel tones. A small fraction
  (12%) of the original hue is kept for texture variety, but the duotone
  gradient dominates. Brightest speckle points land at the near-white top of
  the gradient, matching the reference's bright star highlights.
- **Subtler repeat:** replaced the hardcoded `TILE_PX` pixel constants
  (900/225) with a fixed repeat COUNT (`REPS_X, REPS_Y = 24, 18`, up from
  the implicit 8x6), with `TILE_PX` derived from that. 3x more repeats per
  axis means each individual tile is 3x smaller and visually subtler, while
  everything else (seamless tiling, band-pass structure, speckle) scales
  automatically since those are already expressed as tile-relative fractions
  or resolution-relative physical sizes.
- Introduced `RES_SCALE = POSTER_W / 1800` to properly separate two
  previously-conflated concepts: physical repeat size (tied to `TILE_PX`,
  now driven by `REPS_X/REPS_Y`) vs. physical grain/speckle size (should stay
  a fixed real-world size regardless of tile size, so it now scales with
  actual rendering resolution via `RES_SCALE` instead of with `TILE_PX`).

Verified: full-res render downsampled to preview size visually matches the
direct preview render (scale-covariance still holds after the repeat-count
change), and a 3-tile native-resolution crop shows clean seams with dense,
even grain.

## Iteration 5: fixed blockiness and low fidelity

User feedback on iteration 4: tiling looked "a little too blocky" and image
fidelity was low. Both were real, diagnosable problems, not just taste:

- **Low fidelity root cause:** the detail layer's `lo_radius` blur (1.0 *
  RES_SCALE) was smoothing away crisp fine detail before the band-pass even
  ran, and the source (`nasa_eagle_nebula_wise.jpg`, a WISE infrared image)
  is inherently soft/low angular resolution compared to an optical Hubble
  image. Fixed by dropping `lo_radius` to a near-zero value (0.4x) and
  switching to Pillars of Creation (crisp optical Hubble image) as a
  detail source, plus reducing the resample ratio (win_px ~1.3x tile size
  instead of 2x) so less native detail gets averaged away.
- **Blockiness root cause, take 1:** `hi_radius` (mid-scale structure size)
  was 0.16x the tile size, producing large, chunky blob-like features
  relative to the tile -- reduced to 0.09x.
- **Blockiness root cause, take 2 (the real one):** switching to Pillars of
  Creation initially made things crisper but MORE blocky -- a very
  recognizable "V" cluster (a bright star's diffraction spike, an artifact
  of the telescope optics) was landing in the same relative position every
  tile, an even more obvious repeat than before. `best_detail_crop` always
  deterministically picks the single highest-scoring window, and that
  window was consistently the dramatic bright star Pillars of Creation is
  famous for. Two fixes: (1) added an explicit penalty for windows
  containing any near-saturated pixel (`hot_energy` in
  `best_detail_crop`), since diffraction spikes are thin high-contrast
  lines that don't trip the existing macro-edge penalty but are exactly
  the kind of single-feature landmark that reads as "blocky" once tiled
  hundreds of times; (2) blended band-passed crops from THREE sources
  (Pillars, Mountains of Creation, Eagle Nebula) instead of one, renormalized
  after averaging, so no single source's standout feature dominates every
  repeat -- the tile reads as varied woven texture instead of one stamped
  motif.

Verified: native-resolution crops (preview and full) now show crisp,
sparkling fine detail with no single dominant recognizable landmark, and the
full-res render still matches the direct preview once scaled.

## Iteration 6: architecture fix -- horizontal-only tiling, real vertical variation

User feedback: the poster still needed "more visual variation throughout,"
though the color gradient itself was good. Rather than keep tuning the same
2D-repeating-tile architecture, looked directly at real Magic Eye reference
images (DuckDuckGo image search for "magic eye"). Two examples inspected
closely both showed the same structure: the pattern clearly repeats at a
small scale LEFT-TO-RIGHT, but top-to-bottom the content changes freely --
one reference even showed distinct horizontal color bands (blue, then red/
pink, then purple, then tan) each with their own small horizontal repeat.
None of the references repeat as a small tile in a 2D grid.

This explains why every previous iteration still felt too uniform even
after tuning frequency content, color, and density: a 2D-repeating tile is
inherently more repetitive than the reference architecture, no matter how
the tile's own content is tuned, because it forces the exact same content
to recur both across AND down the poster.

Rebuilt around a different structure:
- `build_detail_strip` builds a full poster-HEIGHT strip (width = one small
  tile) that is seamless horizontally only. It stacks several independent
  band-passed segments (different photo crop per segment, via a new `seed`
  parameter threaded through `best_detail_crop`/`detail_tile`) with a
  cosine cross-fade at each vertical junction -- no vertical tiling means
  no vertical seamlessness constraint, so segments can have genuinely
  different content instead of repeating.
- This strip is then tiled only horizontally (`reps_x` times) to fill the
  poster width -- matching the reference's "repeats left-right, varies
  top-to-bottom" structure directly.
- Fine speckle is now generated across the whole strip height at once
  (rather than one small tile) so it also varies down the poster instead of
  repeating in a small grid.
- `best_detail_crop` gained a `seed` param: it jitters the search grid's
  starting offset so different segments/sources land on different crops
  instead of all finding the same single global-best window.

Performance fallout and fixes (this restructuring made the naive version
far slower -- ~20 segments now instead of one 2D tile):
- `best_detail_crop` was reloading and re-blurring each FULL source photo
  from scratch on every call; with ~20 segments x 3 sources that's ~60
  redundant reloads of multi-megapixel images. Added `_SCORE_CACHE` keyed
  by (path, win_px, macro_penalty) -- the expensive load+blur+score step
  doesn't depend on `seed`, only the final argmax search does, so this
  correctly caches across all calls for the same source. Preview render
  time dropped from ~20s to ~3s.
- Separately, `--full` renders were timing out entirely (issue was NOT the
  segment work, confirmed by direct profiling). Root cause:
  `color_wash`/`smooth_noise_field` run a Gaussian blur with a huge kernel
  (~15-20% of the canvas, ~900-1000px) directly on the full 7200x5400
  canvas -- 10-25 seconds PER CALL. Since the blur's input is always
  already-upsampled from a handful of samples (a 5x4 photo average or raw
  noise), it has no real high-frequency content to begin with, so blurring
  a small proxy (`_blur_broad`: downsample to ~220px wide, blur there,
  upsample back) is visually indistinguishable and orders of magnitude
  cheaper. Full-res render time dropped from timing out (>45s) to ~16s.

Verified: full-res render downsampled to preview size visually matches the
direct preview render (scale-covariance still holds), and a native-
resolution crop from partway down the poster shows crisp, dense texture
with clear horizontal repetition and no obvious vertical tiling grid.

## Iteration 7: discernible form from real photos, and correcting repeat scale

User feedback, two rounds: (1) "The base image which is being tiled still
looks like a small image being repeated. Looking at the reference images,
there is a lot of discernable form coming from specific images" -- i.e. the
opposite problem from iterations 1-3: we had over-corrected toward
featureless abstract texture, when real posters actually show real,
recognizable structure from their source photos (dust-pillar silhouettes,
wisps, filaments), not homogeneous grain. (2) "the repetition is happing at
a higher frequency than on the actual posters" -- the tile itself was also
too small/frequent regardless of content.

Both are fixed by the same lever (bigger, richer tile) plus one supporting
change:

- **`hi_radius` widened from 0.09x to 0.30x tile size** in `detail_tile`,
  keeping far more real mid-scale structure (the actual nebula silhouettes
  and filaments) instead of band-passing it away. Only the near-DC average
  is now removed.
- **Single source per segment instead of 3-source blend**
  (`path = paths[seed % len(paths)]`), with `macro_penalty` lowered from 1.0
  to 0.4 in `best_detail_crop`. Averaging 3 sources was exactly what
  destroyed "discernible form" -- blending independent photos washes out any
  one photo's real contrast/edges into mush. A single source, allowed to
  show more of its own macro structure, reads as genuine photographic form.
- **Knee-compression threshold loosened from 2.2 to 3.2 std**, since
  genuine bright structure (not just outlier noise) should now be allowed to
  read clearly rather than being flattened.
- **`REPS_X` reduced from 24 to 10, then to 8** (two steps, matching the two
  feedback rounds): first to give each repeat unit more room to carry
  discernible form without looking like "a small image repeated" at
  excessive frequency, then further reduced after the user flagged that
  repeat frequency was still higher than real posters. Larger `TILE_PX`
  (900 at full-res, up from 300) is the direct lever for both complaints --
  a bigger tile is both less frequent AND has more room to contain real
  form.

Performance impact: larger `TILE_PX` means bigger per-segment FFT/blur
windows, so full-res render time rose from ~16s (end of iteration 6) back up
to ~39.6s -- still under the 45s tool-call ceiling but with less headroom.
If tile size or segment count increases further, will need another pass on
`_blur_broad`/`_SCORE_CACHE`-style optimization to stay under the limit.

Verified: native-resolution crop
(`debug_full_native_v9.png`) shows a clearly recognizable Pillars-of-
Creation-style dust pillar silhouette with genuine filament/wisp detail and
dense star sparkle -- real photographic form, not abstract texture. Full-res
downsampled-to-preview comparison shows 8 clean horizontal repeats with
three visually distinct vertical bands (from the 3 independent segment
sources), matching the "repeats left-right, varies top-to-bottom, with
discernible form" reference structure.

## Iteration 8: dial back resolution/contrast, add more source color, fix a real seam defect

User feedback: iteration 7 was "getting much better but slightly
overcorrected" -- wanted resolution somewhere between the recent extremes,
contrast was too high (losing fidelity), and separately asked for "a little
more color from source images."

Direct parameter changes:
- `REPS_X`: 8 -> 12 (between the 8 that felt overcorrected and the 24/10
  tried earlier).
- `detail_tile`'s post-band-pass gain: 1.8 -> 1.3, and the outlier knee:
  3.2 -> 2.6 std (less aggressive punch, closer to source fidelity).
- `duotone_recolor`: `contrast` 1.3 -> 1.1, `gamma` 0.85 -> 0.95 (flatter
  curve, less crushed shadows/blown highlights).
- Detail-layer overall gain before adding to the wash: 1.3 -> 1.0.
- `hue_keep` (fraction of original photo hue let through the duotone
  gradient): 0.12 -> 0.28, directly for "more color from source images."

While checking this render at native resolution, found a real defect that
hadn't been inspected before: a hard, ugly seam every segment boundary --
not a brightness step, but a full color/texture mismatch (one segment
olive-yellow and diffuse, the next pink-gray and sharp). Debugged in stages:

1. First hypothesis: brightness/contrast mismatch between independently-
   generated segments. Fix: normalize each segment to a shared std before
   cross-fading. Reduced but did not remove the artifact.
2. Second hypothesis: cross-fading raw pixel values directly superimposes
   two different periodic fine-texture patterns, producing a beat/
   interference pattern. Tried widening the seam (spread it out -- no
   effect) and splitting each segment into low/high frequency components at
   the seam, blending only the smooth part and hard-cutting the fine
   texture. Still no meaningful change -- because the initial split radius
   was far too small relative to the actual mid-scale structure the widened
   `hi_radius` (iteration 7) was specifically preserving, so almost nothing
   ended up in the "low" bucket and the hard-cut still landed mid-structure.
   Fixed the radius to match; still didn't remove the artifact.
3. Actual root cause, found by inspecting the raw (pre-recolor) detail strip
   directly: two adjacent segments differed in overall color BALANCE (per-
   channel mean/std), not just luminance -- e.g. the WISE infrared Eagle
   Nebula source is olive/yellow-toned while the optical Hubble sources are
   pink-gray. This was always present but was being hidden by the old low
   `hue_keep` (0.12) -- the duotone recolor was washing 88% of any raw color
   toward the same fixed palette regardless of source, hiding the mismatch.
   Raising `hue_keep` for "more source color" let much more of that
   clashing raw hue straight through, exposing it. Fixed by matching
   per-channel mean AND std across segments (not just overall luminance)
   before cross-fading.
4. Even after per-channel color matching, a hard-edged transition remained.
   Final root cause: it isn't a math/blending bug at all -- the WISE source
   has a fundamentally different TEXTURE character (soft, large diffuse
   blobs) from the two crisp optical Hubble sources, and no mean/std
   normalization can make one texture type look like another. Whenever the
   round-robin source selection in `detail_tile` landed on the WISE image,
   that segment read as a visibly different "fabric" from its neighbors.
   Fixed at the root: dropped `nasa_eagle_nebula_wise.jpg` from
   `detail_sources` entirely (kept only in `wash_sources`, where blending
   several sources into a soft color field tolerates the mismatch fine).
   `detail_tile` now round-robins only Pillars of Creation and Mountains of
   Creation, both crisp optical Hubble images with matching character.

This was a genuinely new defect (not a regression from the resolution/
contrast/color changes above), just never inspected directly until now --
earlier native-resolution checks happened to land on crops that didn't
cross a segment seam.

Verified: full-res render (~26s, comfortable margin under the 45s timeout --
the smaller `TILE_PX` from higher `REPS_X` more than offset the cost of the
extra per-segment normalization step) shows a full-height, full-width
comparison with no visible hard seams, consistent pink/purple/violet color
throughout, softer contrast than iteration 7, and clearly recognizable
pillar/nebula silhouettes repeating ~12 times horizontally. One residual,
minor artifact: a faint fine horizontal scanline texture visible at native
resolution in some regions, likely inherited from source-photo compression/
sensor readout rather than anything in this pipeline -- flagged for the next
comparison pass but not obviously objectionable (reads similarly to fabric-
print grain).

## Iteration 9: fix a real vertical-line bug, and stop the obvious A/B vertical rhythm

User feedback on iteration 8: "a little rough. There are a lot of hard seams
and the repeating patterns vertically are pretty obvious." Two genuinely
different problems, both found by direct inspection rather than guessing:

1. **New vertical banding bug**, introduced by this session's own earlier
   fix. Iteration 8 replaced the full 2D `periodic_smooth_decompose` with a
   per-row 1D-only version (`periodic_smooth_decompose_x`) to try to fix
   what turned out to be an unrelated color-mismatch seam problem. Isolating
   a single tile before/after that step showed the 1D version was injecting
   sharp vertical stripes that weren't in the source crop -- dividing by
   `2*cos(2*pi*k/w) - 2`, which is very close to zero for any small non-zero
   k, per row independently amplifies low-horizontal-frequency content far
   more aggressively than the full 2D version (whose denominator is only
   near-zero when BOTH the x and y frequency are near zero, a much
   narrower, better-behaved singularity). Tried a roll+mirror-blend
   alternative instead -- that introduced a different, worse defect (a
   visible symmetric crease at every tile boundary), because mirroring
   asymmetric real structure -- the very pillar/wisp shapes iteration 7
   deliberately preserved -- is visibly wrong, unlike mirroring pure grain.
   Fixed by reverting to the original full 2D `periodic_smooth_decompose`,
   which has neither problem and was already proven across iterations 2-7.
2. **Obvious vertical A/B rhythm.** With only 2 detail sources (Pillars and
   Mountains of Creation, after dropping the WISE image last iteration),
   `build_detail_strip`'s round-robin has no choice but to alternate every
   single segment. Two contributing causes, both fixed: (a)
   `best_detail_crop`'s `seed` only jittered the search grid's STARTING
   offset by a fraction of one grid step, so nearly every seed still landed
   on the same global-best window -- different segments using the same
   source were literally cropping the same content. Fixed by collecting the
   top-N distinct local maxima (spatially separated via non-max
   suppression) and using `seed` to choose among them, so same-source
   segments now genuinely differ. (b) Even with different crops, strictly
   alternating between only 2 sources every segment is itself a mechanical
   period-2 rhythm. Fixed by slicing `nasa_four_famous_nebulae.jpg` (a
   4-panel composite) into 4 individual single-photo images (trimming off
   the white divider borders first) and adding them as 4 more same-
   character (crisp Hubble optical) sources, via a new
   `_slice_composite_panels` helper -- 6 sources total breaks the strict
   A/B/A/B pattern into something far less mechanical.
   `best_detail_crop` also needed a small robustness fix: it could crash
   (`ValueError: high <= 0`) when a source (one of the smaller sliced
   panels) was too small relative to the requested crop window to produce
   any search candidates -- added a center-crop fallback for that case.

Verified: full-res render (~31s, still comfortable under the 45s ceiling)
shows clearly different content in every segment band (no repeated crops,
no strict alternation), no vertical banding artifacts, and no visible hard
seams in a native-resolution crop spanning two segment boundaries.

## Iteration 10: fix the last hard seam line, ease off the forced palette

User feedback: "a few hard horizontal lines still, and the color is still a
bit over contrasted -- its okay to have some other colors, we don't need to
normalize it so hard towards the palette."

Seam line, root cause finally nailed down by direct before/after
inspection: reverting to the full 2D `periodic_smooth_decompose` last
iteration (to fix a vertical-banding bug) brought back the ORIGINAL
suspected defect from iteration 9's first attempt -- the full 2D version
corrects for a vertical (top-to-bottom) wraparound discontinuity that
`build_detail_strip` doesn't need (segments are never tiled vertically,
only cross-faded), and that correction concentrates at each tile's top/bottom
rows. Stacking tiles turned it into a visible bright line at every segment
seam. So both single-axis attempts this session were half-right: the 1D
per-row FFT version (first try) correctly avoided the y-artifact but was
numerically unstable (dividing by a near-zero denominator at low x-
frequency injected vertical banding); the full 2D version (reverted to,
last iteration) is numerically fine but reintroduces the y-artifact.
Fixed by keeping the 1D per-row approach but regularizing it: instead of
dividing through the near-zero low-frequency denominator, drop (zero) the
correction for the lowest few horizontal frequencies entirely rather than
computing it unstably. Losing the very lowest frequencies from this
correction only costs an almost-flat gradient across one tile, which
`color_wash` already supplies separately -- so nothing visually important
is lost, and the sharp discontinuity that actually mattered is still fixed
by the remaining, well-conditioned higher-frequency terms.

Color: `hue_keep` raised again, 0.28 -> 0.45 (previous iteration's 0.28 was
itself already a raise from 0.12, but user feedback indicates it's still
skewing too hard toward the fixed pink/blue/purple gradient). Also
flattened `duotone_recolor`'s tone curve further: `contrast` 1.1 -> 1.0,
`gamma` 0.95 -> 1.0 (both now neutral / no-op on top of the duotone-vs-
original blend, so the only remaining "shaping" of the image is the
duotone-vs-hue_keep blend itself, not an additional contrast push).

Verified: full-res render (~33s, still under the 45s ceiling) shows no
visible hard line at the same seam location that was previously affected,
and native-resolution crops show warmer gold/orange tones from the source
photos showing through alongside the pink/purple base instead of everything
reading as a single uniform palette.

## Iteration 11: the seam fix from iteration 10 left a straight hard-cut line

User pointed to a specific screenshot showing a few unblended horizontal
lines still present (with more elsewhere). The line was traced to
`build_detail_strip`'s own cross-fade code, not the decomposition fix from
iteration 10: the fine-detail ("hi") component is deliberately hard-cut
(not blended) at the seam midpoint to avoid the interference/ghosting
problem from iteration 8 -- but that cutover always happens at the exact
same row for every column, so it reads as a single ruler-straight line
across the whole tile width. A straight line is an unusually strong visual
feature (the eye is very sensitive to long straight edges specifically),
which is why it stood out so much despite being a "small" discontinuity.

Fix, in two attempts:
1. First tried jittering the cutover row per COLUMN using smooth,
   low-frequency 1D noise, hoping to turn the line into an irregular curve.
   This backfired -- a smooth, low-frequency wave that repeats identically
   at every horizontal tile period is itself a very recognizable motif (a
   scalloped decorative border), arguably more obvious than the straight
   line it replaced.
2. Switched to fine, HIGH-frequency per-pixel noise (independent per row
   AND column, only lightly smoothed to avoid single-pixel harshness) for
   the cutover threshold. This reads as grain/static rather than any kind
   of coherent line or curve, blending much better into the surrounding
   fine texture (which is genuinely grain/speckle anyway).

Verified: at the same crop location as the user's screenshot, the seam is
now a faint, slightly noisier band rather than a hard line -- a real
improvement, though not perfectly invisible at close native-resolution
inspection. Flagging this honestly rather than claiming it's fully solved:
if it's still noticeable enough to matter at print size, the next lever to
pull is probably a wider seam (more rows over which the cutover noise is
spread) or a finer split_radius so more of the mismatch lands in the
smoothly-blended "lo" component instead of the hard-cut "hi" one.

## Iteration 12: fixed a new vertical seam introduced by iteration 10's fix

User feedback pointed at a specific screenshot showing a vertical seam
(distinct rectangular patch, misplaced-looking star) down the middle of a
horizontal tile repeat, in addition to the horizontal seams from iteration
11. Root cause: iteration 10's `periodic_smooth_decompose_x` fix, which
hard-zeroed the correction for the lowest few horizontal frequencies to
avoid an earlier division-by-near-zero instability, left the left/right
edges of the tile genuinely under-corrected at exactly those frequencies --
which shows up as a visible vertical seam every time the tile repeats
horizontally (12 times across the poster). This was a real regression from
that "fix," not a pre-existing issue.

Fixed properly with Tikhonov/Wiener-style damped division:
`shat = vhat * denom / (denom**2 + eps)` instead of `vhat / denom`, with
`eps` chosen so the correction's peak amplification is capped at a fixed
`max_amp` rather than being unbounded. Unlike hard-zeroing, this still
applies a (smoothly tapered, not full-strength) correction at every
frequency including the low ones -- so the left/right edges are actually
brought into alignment instead of being left as-is, while frequencies where
the original division was unstable are damped down instead of blowing up.
This is the correct general-purpose fix for a rank-deficient/ill-
conditioned linear solve, and it's what should have been used from the
first attempt at an x-only decomposition this session, rather than either
of the two failed approaches (unregularized division, then hard cutoff).

Verified: isolated a single tile tiled 6x horizontally with no full
poster context -- no vertical banding. Checked two different regions of the
full-res render at the tile boundary -- no visible vertical seam at either.
Horizontal seams (see iteration 11) are unchanged by this fix and still
present as a faint noisy band, not yet perfectly invisible.

## Iteration 13: replace the noisy-band seam with a continuous dissolve

User feedback: "edges still have rough artifacts" (a screenshot showed the
seam band's scratchy texture, and what looked like a vertical line inside a
single-tile-width crop -- the latter is very likely genuine source-photo
structure, e.g. a dust lane, not a stitching artifact, since it didn't
appear at any actual tile boundary in repeated checks).

Root cause of the "rough" complaint: iteration 11's fix (fine per-pixel
noise threshold) replaced a straight hard-cut LINE with a fixed-WIDTH noisy
BAND -- better, but that band still has its own hard start and end (the
rows where the noisy zone begins/ends are still a boundary, just jagged
instead of straight, which read as "rough" scratchy edges).

Real fix: stop treating this as "pick a cutover row or band" at all. Use
the existing cosine ramp value directly as a per-pixel PROBABILITY of
drawing from the new segment vs. the previous one (a stochastic dissolve),
instead of comparing it to any kind of threshold/band. At ramp=0 the
probability is 0 (fully previous segment), at ramp=1 it's 1 (fully new
segment), and it graduates continuously in between -- there's no fixed-size
zone with edges of its own anymore, so there's nothing left to look
"rough" at a boundary. Only lightly smoothed the underlying random draw to
avoid single-pixel-harsh noise, without reintroducing any coherent edge.

Verified: same crop location as previous feedback now shows a graded
dissolve with no visible band boundary, and multiple tile-boundary checks
still show no vertical seam (confirming iteration 12's Tikhonov fix holds).

## Iteration 14: the seam workaround itself was the remaining problem

User feedback: "getting better but the edges are still noticeable" -- the
dissolve from iteration 13 was smoother than a hard band, but still
visibly grainier than the surrounding texture.

Stepped back rather than continuing to patch the same approach: every fix
since iteration 8 (hard-cut, noisy band, ramp-dissolve) was built on top of
a lo/hi split whose entire purpose was to avoid directly cross-fading two
segments' full pixel content, because iteration 8 diagnosed that as causing
a "beat/interference pattern." But that diagnosis was made BEFORE the real
root cause of the original bad seam was found -- a texture-TYPE mismatch
from an infrared source mixed with optical ones, fixed back in iteration 9
by dropping that source. Every fix since then has been sanding down the
side effects of a workaround for a problem that was actually fixed a
different way three iterations ago. Any per-pixel selection between two
different fine-detail fields (hard cut, noisy threshold, or probability
dissolve) is, unavoidably, a form of dithering, and dithering always looks
grainier than either source alone -- no amount of reshaping the selection
pattern was ever going to fully fix that, because the dithering itself was
the problem.

Removed the lo/hi split and all three selection schemes entirely, replaced
with a single plain cosine cross-fade of each segment's full pixel content
-- the simplest possible approach, and the one iteration 8 had originally
ruled out. Tested directly rather than assuming: with segments now properly
matched in color balance (per-channel mean/std, from iteration 9) and drawn
only from texture-compatible sources (iteration 9's source list fix), the
plain blend shows no visible ghosting or interference pattern anywhere.

Verified: same crop location as the last two rounds of feedback now shows a
smooth, ordinary-looking transition with no band, no line, no grain spike --
visually indistinguishable from a non-seam region of the texture. Checked
across the whole poster width (12 horizontal repeats) with no interference
pattern visible at any of them. Removed the now-dead `_lo_hi_split` helper.

## Validation checklist (re-run after each iteration)

- [x] Real, discernible photographic form visible (not abstract grain) --
      reversed from the iteration 1-3 goal after direct reference comparison
      showed real posters use recognizable structure, not homogeneous noise
- [x] Grain/sparkle layer still present as an accent, not the dominant content
- [x] Color changes gradually across the poster, not in repeating stripes
- [x] The tile repeats seamlessly horizontally; vertical content varies freely (not tiled)
- [x] Repeat frequency (~8 across the poster width) matches real poster scale, not higher
- [x] Preview render is a trustworthy proxy for the full-res print (scale-covariant)
- [ ] Full-res render time (~39.6s) has shrinking headroom under the 45s tool-call limit -- watch on next iteration
