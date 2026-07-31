# Stereogram plan: sharp, high-fidelity autostereograms

Goal: outputs that match `reference art/` — the Romulan Encounter poster, the
bicycle stereogram, and the Magic Eye book cover. Sharp fusion, clearly
readable hidden form, cover art that looks good flat. First proving ground:
Enterprise-D. Resolution must be configurable: screen-res for proofs,
print-res (7200x5400 @ 300dpi) for finals.

## Diagnosis: why current outputs fail

Reviewed `bad output/`, `output art/`, the reference images, and
`code/generate_stereogram_v2.py`. Three root causes, in order of impact:

### 1. The rendering algorithm is wrong for high-fidelity output

`render_stereogram` uses continuous phase accumulation: a per-row texture
coordinate advances at rate `pw/sep`, compressing pattern content wherever
depth rises. Two structural problems:

- **Cumulative rightward smear.** Distortion accumulates left-to-right and
  never resets (except the hard background snap). Everything to the right of
  a foreground feature inherits its phase drift. This is exactly the
  horizontal smearing visible in `output art/stereogram_enterprise3_final_preview.png`
  — long stretched streaks trailing off the saucer to the right edge.
- **Texture compression destroys the pattern.** With `S_MIN/S_MAX = 440/600`,
  foreground texture is compressed to ~73% of its width — a 27% squeeze that
  visibly mangles the cover art on the object itself. Reference posters show
  crisp, undistorted-looking pattern everywhere; the hidden object is carried
  by shifted *copies*, not squeezed texture.

**Fix:** replace with the standard symmetric constraint-satisfaction
algorithm (Thimbleby–Inglis–Witty, "Displaying 3D Images: Algorithms for
Single-Image Random-Dot Stereograms"): per row, link pixel pairs
`(x - s/2, x + s/2)` for local separation `s`, with hidden-surface removal,
then propagate colors through the union-find/linked constraints seeded from
the pattern strip. Properties we need and phase accumulation lacks:
distortion is distributed symmetrically around each feature instead of
accumulating rightward; occlusion is handled generally (not just
background-through-hole); and the pattern is never resampled/squeezed — every
output pixel is an exact pattern pixel, which is where reference-grade
sharpness comes from.

### 2. The depth budget is far too large

`S_MIN/S_MAX = 0.73` is a huge disparity range. Large depth budgets cause:
wide gaps/repeat-breaks at object edges, painful fusion, and the melted-taffy
look. Published practice and the references imply a much shallower budget
(near-plane separation ~85–95% of far-plane separation), with the shape read
coming from depth *gradation within* that narrow band, not raw pop distance.

**Fix:** depth budget becomes a tunable `depth_gain`, default ~0.12–0.15
(i.e., s_min ≈ 0.86·s_max). Tune by proof, not by taste at native zoom.

### 3. Depth maps waste their range and have hostile gradients

`depthmap_enterprise_v2_full.png` shows the saucer as a near-uniform white
dome spanning the full 0–1 range, with the engineering hull barely darker
than background. Consequences: most of the disparity budget is spent on one
flat blob; steep edge gradients everywhere; interior detail (saucer rim,
bridge, nacelle struts) contributes almost nothing.

**Fix:** a depth-conditioning stage (new script) between EXR extraction and
rendering: histogram-equalize / gamma the *object's* depth values so interior
structure uses most of the range, clamp background to exactly 0, mildly
smooth only *along-surface* noise (never soften silhouette edges — sharp
depth edges are fine in the symmetric algorithm and are what make the ship
read crisply), and optionally posterize-then-smooth for a sculpted-relief
look like the references.

### Secondary: pattern requirements (mostly already solved)

The cover-art work in PLAN.md (iterations 1–14) produced the right *look*
(`reference art/cover_art_v3_full.png`, `pattern_tile_final_preview.png`) but
those pieces weren't built as strict-period tiles matched to `s_max`, which
is non-negotiable: the pattern strip must be exactly `s_max` px wide and
seamlessly periodic, or the background renders distorted. Requirements for
the render-facing pattern strip:

- Width exactly `s_max`; horizontally seamless (the v3 pipeline already does
  this via the regularized periodic decomposition).
- Full poster height with vertical variation (already the v3 architecture).
- Dense high-frequency, high-local-contrast detail *everywhere* — fusion
  locks onto fine contrast; the failed `bad output/stereogram_enterprise_final_preview.png`
  (pure horizontal color wash, no visible texture) shows what happens when
  local contrast is too low. Add a minimum-local-contrast check to the
  pattern build.
- Avoid long horizontal streaks in the pattern (they carry no disparity
  signal); the references are dominated by isotropic sparkle + curling
  mid-scale forms.

## Implementation plan

New code lives in `code/`, one shared library + thin drivers. All geometry
parameters derive from a single config: `(width_px, height_px, dpi,
viewing_distance_in, eye_sep_in, depth_gain)` with two presets — `screen`
(proof) and `print` (7200x5400 @ 300, s_max ≈ 0.6–0.9in at 300dpi ≈
180–270px; the old 600px/2in period is likely too wide for comfortable
fusion at arm's length and should be revisited against the references, which
show many more repeats across the width).

1. **`stereogram_core.py`** — symmetric constraint-satisfaction renderer
   (per-row pixel linking, hidden-surface removal, pattern-seeded coloring),
   config presets, and geometry helpers. Pattern pixels are copied, never
   interpolated/squeezed.
2. **`depth_prep.py`** — EXR → conditioned depth map: normalize, equalize
   object range, clamp background, edge-preserving smoothing. Emits both
   `.npy` (float, no quantization) and a preview PNG to
   `intermediary artifacts/`.
3. **Pattern strip builder** — adapt the v3 cover-art pipeline to emit an
   exact-`s_max`-width strip per config preset, plus the local-contrast
   check. Reuse, don't rewrite: the visual style is already validated
   against the references.
4. **`verify_stereogram.py`** — automated verification, run on every render:
   - **Depth decode:** recover the disparity field from the finished image
     via per-row normalized cross-correlation between windows at candidate
     separations; compare decoded depth to the input depth map (correlation
     score + side-by-side preview image). This directly measures "is the
     hidden image actually there and sharp" instead of eyeballing.
   - Background period check (keep the existing autocorrelation test).
   - Local-contrast map of the output (flags dead low-contrast regions).
   - Silhouette check: decoded ship mask vs. depth-map mask (IoU).
5. **Proof loop (screen preset):** render Enterprise-D proofs, run
   verification, and iterate on `depth_gain`, `s_max`, and depth
   conditioning until the decoded depth is clean and fusion is comfortable.
   Log iterations in this file, same discipline as PLAN.md.
6. **Final render (print preset)** only after the screen proof passes
   verification and your eyeball test. Verify the print render's decoded
   depth matches the proof's (scale-covariance check, as in the cover-art
   work). Deliver alongside a small viewing-size preview.

## Open questions / risks

- The chunked-row memory strategy must carry over; the symmetric algorithm
  is also per-row-independent, so this is straightforward.
- The 45s tool-call ceiling bit the cover-art work repeatedly; the
  union-find pass is heavier than cumsum. Mitigate with numpy-vectorized
  linking per row (or numba if needed) and by proofing at screen res.
- Depth-decode verification needs its window/search parameters tuned once
  against a known-good reference (e.g., decode `reference art/bicyclestereogram.jpg`
  first — if the decoder can read the bicycle, it's trustworthy).
- Whether generated-art tiles fuse as well as the references' hand-tuned art
  is the residual aesthetic risk; the local-contrast metric plus decode
  score make it measurable instead of vibes.

## Iteration log

### Iteration 1 (screen proof) — pipeline built end-to-end, first passing render

- `stereogram_core.py`: symmetric TIW renderer (numba), presets `screen`
  (1800x1350, 2x oversample) and `print` (7200x5400), `s_max = width/reps`,
  reps=15, mu=0.25 (near/far 0.857).
- Decoder calibrated on `reference art/bicyclestereogram.jpg` (period ~120px
  found automatically; tricycle decodes cleanly) — verifier trustworthy.
- Synthetic random-dot smoke test: depth_corr 0.995, IoU 0.948. The
  smearing and squeeze failures of the phase-accumulation renderer are gone
  by construction.
- `depth_prep.py` on enterprise2.exr (native 7200x5400 Z): eq=0.5
  equalization spreads hull/nacelles into the mid-range instead of one flat
  white saucer blob; interior std 0.242.
- `build_pattern_strip.py`: v3 detail-strip pipeline reused via module
  import; wash/hue moved to y-only (x-variation slower than the period
  cannot survive rendering); speckle 0.09; contrast audit: median 22.8,
  dead 0.01%.
- Enterprise-D screen proof: mean NCC 0.83, depth_corr 0.835, IoU 0.794,
  background period exactly 120. Decode shows a sharp, fully readable ship.
  Render 0.4s at screen res.
- Open items: IoU just under the 0.8 bar (partly decoder quantization);
  eyeball fusion test pending; print render + scale-covariance check
  pending; consider eq/mu sweep after visual feedback.

### Iteration 2 — wash flattening, coffee proof, print render

- Coffee mug screen proof: depth_corr 0.884, IoU 0.78; the handle's
  see-through hole decodes correctly (the case that broke the old
  renderer).
- Feedback: middle of the poster read lighter. Root cause: the y-only color
  wash's luminance profile. Fixed with `--wash-flatten` (default 0.75):
  per-row luminance pulled toward the global mean, hue drift kept. Metrics
  unchanged or better (enterprise IoU 0.79 -> 0.80).
- Contrast audit window now scales with resolution (a fixed 9px window on
  the 4x print strip false-flagged 11.5% dead; at matched physical scale
  the print strip audits at 0.24%).
- Print render (7200x5400, s_max=480): ~40s render+save (tool call timed
  out but completed; run verification as a separate step). Decode: corr
  0.816, IoU 0.76 at 1/3-scale decode — consistent with the screen proof,
  scale-covariance holds.

### Iteration 3 — MARRY ME? text piece, all three print renders

- `build_text_depthmap.py`: readability-first text depth maps — one flat
  plane (silhouette-true letterforms), distance-transform bevel (~18% of
  stroke width) against edge shimmer, Poppins-Bold with extra tracking,
  strokes (~164px at print) well above the max disparity delta. "Marry
  me?" proof decoded fully legible; re-cut in all caps per feedback.
- `render_proof.py` gained `--no-verify`: print render + verify in one
  call exceeds the 45s tool ceiling; run them as two calls.
- All three pieces rendered at print res (7200x5400, s_max=480, mu=0.25),
  all verified at 1/3-scale decode, consistent with their screen proofs:
  enterprise corr 0.816 / IoU 0.76; coffee corr 0.859 / IoU 0.75;
  MARRY ME? corr 0.825, text fully legible in the decode.

### Iteration 4 — enterprise3 + production CLI

- enterprise3.exr piece rendered at both presets: best metrics of any
  piece (screen corr 0.908 / IoU 0.846; print corr 0.889 / IoU 0.824) —
  the wider framing fills the canvas better.
- `render_proof.py` generalized to arbitrary depth images: RGB/gray,
  8/16-bit/float, any aspect (letterboxed, not stretched), `--invert`,
  `--autorange`. Verified no regression on existing pieces plus a 16:9
  RGB synthetic (corr 0.937).
- `code/stereogram.py`: production CLI over the validated modules
  (nothing removed or rewritten). Subcommands depth-exr / depth-text /
  pattern / render / verify / selftest / presets; full input validation
  with specific errors instead of tracebacks; arbitrary geometry via
  --width/--height/--dpi/--reps/--mu/--oversample or presets; quality
  gates on verify (--min-corr/--min-iou/--max-dead, exit code 2 on
  failure); synthetic end-to-end selftest (asserts decode corr >= 0.98;
  measured 0.998). Also fixes a 16-bit clipping pitfall when passing PNG
  depth references to verify (normalizes via its own loader).

## Success criteria

- Decoded depth from the output correlates strongly with the input depth map
  (target: obvious ship silhouette in the decode preview, IoU vs. mask ≥ ~0.8).
- Pattern in the output is visually undistorted at native zoom (no smears,
  no squeezed bands), background period exactly `s_max`.
- Fuses comfortably at both screen proof size and print size.
- Cover art quality at or above `cover_art_v3_full.png` / matches the
  reference-art style.
