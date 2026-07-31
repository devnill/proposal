# Regenerating the Blender EXR renders

`source art/*.exr` is **not** in version control. This document explains why,
what you lose, and how to re-create the files.

## Why they aren't committed

Each render is **2,488,863,050 bytes (2.49 GB)** — a 5-part multilayer OpenEXR
at 7200×5400, all channels 32-bit float, `NO_COMPRESSION`. That is 16 full-res
float planes at 155.5 MB each.

Two independent blockers on GitHub Free/Pro:

| Limit | Value | These files |
|---|---|---|
| Git LFS per-file cap | 2 GB | 2.49 GB — **rejected** |
| Git LFS storage quota | 10 GiB | 4 files = 9.3 GB, plus the rest of the repo |

So `*.exr` is in `.gitignore`. Everything else (including
`source art/enterprise.blend`) is tracked in Git LFS.

## What you don't lose

The pipeline's actual inputs are the **conditioned 16-bit depth PNGs**, and
those are committed:

- `intermediary artifacts/depth_enterprise2_eq0.5_g1.png`
- `intermediary artifacts/depth_enterprise3_eq0.5_g1.png`
- `intermediary artifacts/depth_coffee_eq0.5_g1.png`

Every `stereogram.py render` / `verify` step downstream of `depth-exr` runs
from those. You only need an EXR to **re-condition** a depth map with different
`--eq` / `--gamma` / `--sigma`, or to frame a new camera angle.

## What the EXRs were

All four were rendered from `source art/enterprise.blend` (tracked in LFS):

| File | Rendered | Render time | Cycles samples |
|---|---|---|---|
| `enterprise.exr` | 2026-07-01 16:48 | 7:48 | 4096 |
| `enterprise2.exr` | 2026-07-03 11:16 | 7:27 | 4096 |
| `enterprise3.exr` | 2026-07-03 11:36 | 8:10 | 4096 |
| `coffee.exr` | 2026-07-03 12:01 | 3:48 | 4096 |

Common settings, read from the EXR headers:

- Blender **5.1.2**, Cycles, 4096 samples
- 7200 × 5400, `xDensity` 300.0 (300 DPI → 24" × 18" print)
- Color: `lin_rec709_scene`
- Format: multilayer OpenEXR, Full Float (32-bit), **no compression**
- Parts/passes: `Composite.Combined` (RGBA), `ViewLayer.Combined` (RGBA),
  `ViewLayer.Depth` (**Z**), `ViewLayer.Ambient Occlusion` (RGB),
  `ViewLayer.Noisy Image` (RGBA)

**Caveat:** `enterprise.blend` was saved over between renders (its mtime,
2026-07-03 12:33, is after all four). The camera framing it holds now is the
state closest to `coffee.exr`, not to `enterprise.exr`/`2`/`3`.
`enterprise.blend1` is Blender's auto-backup of the previous save
(2026-07-01 22:29). The four camera setups are not individually recoverable —
re-renders will be new framings, which is exactly why the derived depth PNGs
above are the ones kept under version control.

## How to re-render

The only channel the pipeline reads is `ViewLayer.Depth.Z` — see
`extract_z()` in `code/depth_prep.py:44`, which scans parts for a channel name
ending in `Depth.Z`. Everything else in those 2.49 GB is dead weight.

### In Blender (5.1.2 or newer)

1. Open `source art/enterprise.blend`.
2. **View Layer Properties → Passes → Data →** enable **Z**. (Disable
   Ambient Occlusion and Noisy Image unless you want them; they cost 7 of the
   16 planes.)
3. **Output Properties → Format:** 7200 × 5400, 100%.
4. **Render Properties → Sampling → Render:** Max Samples 4096, Cycles.
5. **Output Properties → Output → File Format:** OpenEXR MultiLayer,
   Color Depth **Full Float (32-bit)**, Color **RGBA**,
   Codec **ZIP** — *not* None. This is the setting that produced 2.49 GB files.
6. Render (F12), save to `source art/<name>.exr`.

### Headless equivalent

```sh
blender -b "source art/enterprise.blend" \
        -o "//source art/enterprise4_" \
        -F OPEN_EXR_MULTILAYER -x 1 -f 0
```

Scene settings (resolution, samples, passes, codec) come from the .blend, so
set them there first — or drive them with a `-P` Python expression.

### Making a re-render small enough to commit

If you want the EXR under version control, render a **depth-only, compressed**
pass: disable every pass except **Z**, and set codec to **ZIP**. A single
float Z plane at 7200×5400 is 155 MB raw and compresses well on smooth depth
data — comfortably under the 2 GB LFS cap. `.gitattributes` already routes
`*.exr` to LFS, so you would only need to drop the `*.exr` line from
`.gitignore` (or `git add -f` the one file).

## Feeding a new EXR into the pipeline

```sh
python3 code/stereogram.py depth-exr "source art/enterprise4.exr" \
    -o "intermediary artifacts/depth_enterprise4_eq0.5_g1.png" \
    --eq 0.5 --gamma 1.0 --sigma 2.0
```

Then continue with `pattern` / `render` / `verify` as described in
`STEREOGRAM_PLAN.md`. Note `depth-exr` needs the `OpenEXR` Python module, which
is not present in the default Homebrew `python3` — use the environment the
pipeline was originally run in, or `pip install OpenEXR opencv-python pillow`.
