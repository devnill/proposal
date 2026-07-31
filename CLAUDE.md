# Stereogram project

Goal: generate sharp, high-fidelity autostereograms (Magic Eye-style) with good cover art. Work to date hasn't hit the mark; files are organized by quality/role so past attempts can be used as reference without being mistaken for targets.

## Directory organization

- `reference art/` — **The target.** Good examples of what we're aiming for.
  - `cover_art_v3_full.png` and `pattern_tile_final_preview.png` are *our* generated pieces: they show the best visual style found so far but did NOT produce good stereograms. Use them as style references only.
  - All other images in this directory are great stereograms — sharp, high fidelity, good cover art. These are perfect examples of the ideal output.
- `bad output/` — Examples of extremely poor output stereograms. Reference for what NOT to do. Never emulate these.
- `output art/` — Generated artifacts that might look okay but don't hit the mark. The usual failure: the stereogram effect was not sufficient.
- `intermediary artifacts/` — Images generated along the way to produce an output (depth maps, pattern tiles, previews).
- `code/` — Python scripts used to generate outputs (depth map builders, pattern/tile builders, stereogram generators).
- `source art/` — Source assets everything is generated from (NASA nebula photos, Blender scenes, EXR depth renders, STL model).

## Version control

Binary assets (PNG/JPG/NPY/BLEND/STL) are stored in **Git LFS** — see
`.gitattributes`. A fresh clone needs `git lfs install` first, or the
image files arrive as ~130-byte pointer stubs.

`source art/*.exr` is **gitignored**: the multilayer Blender renders are
2.49 GB each, over GitHub's 2 GB per-file LFS cap. They exist only on the
local disk. The pipeline does not need them — its real inputs are the
conditioned depth PNGs in `intermediary artifacts/`, which are committed.
To re-render or make a lean committable EXR, see
`docs/regenerating-exr-renders.md`.

## Current pipeline (working)

`code/stereogram.py` is the production CLI: `depth-exr`, `depth-text`,
`pattern`, `render`, `verify` (with quality gates), `selftest`, `presets`.
It wraps the validated modules `stereogram_core.py` (symmetric TIW
renderer), `depth_prep.py`, `build_pattern_strip.py`,
`build_text_depthmap.py`, and `verify_stereogram.py` (decode-based
verification). See STEREOGRAM_PLAN.md for the diagnosis, architecture, and
iteration log. Older `generate_stereogram*` / `build_*` scripts predate
this pipeline and are kept for reference only.

## Other files

- `STEREOGRAM_PLAN.md` — Diagnosis of the old failures, the current
  pipeline's design, and its iteration log. Start here.
- `PLAN.md` — Iteration log for the cover-art tile work (v3 pipeline). Documents 14 iterations of texture/tiling/palette fixes and their root causes. Note: this covers cover-art texture quality only; the resulting art still didn't yield good stereograms (fixed later — see STEREOGRAM_PLAN.md; the v3 art pipeline is reused by build_pattern_strip.py).
- `how_to_view.md` — Parallel-viewing instructions and notes from an early iteration (some file references are stale after the reorganization).

## Working conventions

- Before generating anything new, compare against `reference art/` (the target) and check `bad output/` and `output art/` for failure modes already encountered.
- New scripts go in `code/`, generated depth maps/tiles in `intermediary artifacts/`, candidate results in `output art/` until they actually meet the reference bar.
