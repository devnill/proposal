#!/usr/bin/env python3
"""stereogram.py -- production CLI for the autostereogram pipeline.

Unified, hardened front-end over the validated pipeline modules
(stereogram_core, depth_prep, build_pattern_strip, build_text_depthmap,
verify_stereogram). Those scripts remain usable standalone; this tool adds
input validation, clear errors, arbitrary geometry, logging, and stable
exit codes.

Subcommands
  depth-exr    EXR (Blender Z pass) -> conditioned 16-bit depth PNG
  depth-text   text -> readability-tuned 16-bit depth PNG
  pattern      build a pattern strip sized to the render geometry
  render       depth image + pattern strip -> stereogram PNG
  verify       decode a stereogram and score it (optionally gate on
               thresholds -- nonzero exit on failure, CI-friendly)
  selftest     end-to-end synthetic check of the whole pipeline
  presets      show built-in geometry presets

Geometry may be a preset (--preset screen|print) or fully explicit
(--width/--height/--dpi/--reps/--mu/--oversample). Every subcommand
validates its inputs and fails with a specific message rather than a
traceback.

Exit codes: 0 success; 1 usage/input error; 2 quality gate failed.

Examples
  stereogram.py depth-exr enterprise2.exr -o depth.png --eq 0.5
  stereogram.py depth-text "MARRY|ME?" -o marry.png
  stereogram.py pattern --preset print -o strip.png
  stereogram.py render depth.png strip.png -o out.png --preset print
  stereogram.py verify out.png --smax 480 --depth depth.png \
      --min-corr 0.75 --min-iou 0.7
  stereogram.py selftest
"""
from __future__ import annotations

import argparse
import logging
import sys
import tempfile
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))

from stereogram_core import PRESETS, StereoConfig, render_stereogram  # noqa: E402

log = logging.getLogger("stereogram")

EXIT_OK, EXIT_ERROR, EXIT_GATE = 0, 1, 2


class ToolError(Exception):
    """User-facing error: message only, no traceback."""


# ---------------------------------------------------------------- geometry

def add_geometry_args(ap: argparse.ArgumentParser) -> None:
    g = ap.add_argument_group("geometry")
    g.add_argument("--preset", choices=sorted(PRESETS),
                   help="named geometry preset")
    g.add_argument("--width", type=int)
    g.add_argument("--height", type=int)
    g.add_argument("--dpi", type=int)
    g.add_argument("--reps", type=int,
                   help="pattern repeats across the width (s_max = width/reps)")
    g.add_argument("--mu", type=float, dest="depth_gain",
                   help="depth budget, 0 < mu < 1 (default 0.25)")
    g.add_argument("--oversample", type=int)


def resolve_config(args: argparse.Namespace) -> StereoConfig:
    cfg = PRESETS[args.preset] if args.preset else PRESETS["screen"]
    overrides = {k: v for k, v in (
        ("width", args.width), ("height", args.height), ("dpi", args.dpi),
        ("reps", args.reps), ("depth_gain", args.depth_gain),
        ("oversample", args.oversample)) if v is not None}
    if overrides and not args.preset:
        cfg = replace(cfg, name="custom")
    cfg = replace(cfg, **overrides)

    if cfg.width < 320 or cfg.height < 240:
        raise ToolError(f"canvas {cfg.width}x{cfg.height} too small "
                        "(minimum 320x240)")
    if not (0.0 < cfg.depth_gain < 1.0):
        raise ToolError(f"--mu {cfg.depth_gain} out of range (0, 1)")
    if cfg.reps < 2:
        raise ToolError("--reps must be >= 2")
    if cfg.s_max < 32:
        raise ToolError(f"s_max = width/reps = {cfg.s_max}px is too small "
                        "to carry pattern detail (need >= 32); lower --reps "
                        "or raise --width")
    if cfg.s_max > cfg.width // 3:
        raise ToolError(f"s_max {cfg.s_max}px exceeds 1/3 of the canvas "
                        "width; fusion needs several repeats -- raise --reps")
    if not (1 <= cfg.oversample <= 8):
        raise ToolError("--oversample must be in [1, 8]")
    log.info(cfg.describe())
    return cfg


# ------------------------------------------------------------------ helpers

def require_file(path: str | Path, what: str) -> Path:
    p = Path(path)
    if not p.exists():
        raise ToolError(f"{what} not found: {p}")
    if not p.is_file():
        raise ToolError(f"{what} is not a file: {p}")
    return p


def load_depth_image(path: Path, invert: bool, autorange: bool) -> np.ndarray:
    """Any grayscale/RGB, 8/16-bit/float depth image -> float32 [0,1]."""
    raw = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if raw is None:
        raise ToolError(f"cannot decode depth image: {path}")
    if raw.ndim == 3:
        log.info("depth image has %d channels; converting to grayscale",
                 raw.shape[2])
        raw = cv2.cvtColor(raw[..., :3], cv2.COLOR_BGR2GRAY)
    if np.issubdtype(raw.dtype, np.floating):
        depth = raw.astype(np.float32)
    else:
        depth = raw.astype(np.float32) / float(np.iinfo(raw.dtype).max)
    if invert:
        depth = float(depth.max()) - depth
    if autorange:
        lo, hi = float(depth.min()), float(depth.max())
        if hi - lo < 1e-6:
            raise ToolError("depth image is constant; nothing to render")
        depth = (depth - lo) / (hi - lo)
    depth = np.clip(depth, 0.0, 1.0)

    near_frac = float((depth > 0.9).mean())
    far_frac = float((depth < 0.05).mean())
    if far_frac < 0.10:
        log.warning("only %.0f%% of the depth map is far-plane background; "
                    "the pattern needs background to tile cleanly. Inverted "
                    "polarity? (this pipeline wants white = near; try "
                    "--invert)", far_frac * 100)
    if near_frac > 0.5:
        log.warning("%.0f%% of pixels are near-max depth -- likely inverted "
                    "polarity or a flat white background (try --invert)",
                    near_frac * 100)
    return depth


def fit_to_canvas(depth: np.ndarray, cfg: StereoConfig) -> np.ndarray:
    """Aspect-preserving fit, letterboxed with far-plane zeros."""
    dh, dw = depth.shape
    if (dw, dh) == (cfg.width, cfg.height):
        return depth
    scale = min(cfg.width / dw, cfg.height / dh)
    nw, nh = max(1, round(dw * scale)), max(1, round(dh * scale))
    interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    fitted = cv2.resize(depth, (nw, nh), interpolation=interp)
    canvas = np.zeros((cfg.height, cfg.width), dtype=np.float32)
    y0, x0 = (cfg.height - nh) // 2, (cfg.width - nw) // 2
    canvas[y0:y0 + nh, x0:x0 + nw] = fitted
    log.info("depth %dx%d letterboxed to %dx%d", dw, dh, cfg.width,
             cfg.height)
    return canvas


def load_pattern(path: Path, cfg: StereoConfig, strict: bool) -> Image.Image:
    try:
        img = Image.open(path)
        img.load()
    except Exception as e:
        raise ToolError(f"cannot decode pattern image {path}: {e}") from e
    img = img.convert("RGB")
    if img.width != cfg.s_max:
        msg = (f"pattern width {img.width}px != s_max {cfg.s_max}px; the "
               "background only tiles cleanly when they match")
        if strict:
            raise ToolError(msg + " (--strict)")
        log.warning("%s -- resizing to fit (may soften texture; rebuild "
                    "the strip at the right width for best quality)", msg)
        img = img.resize((cfg.s_max, img.height), Image.LANCZOS)
    if img.height < cfg.height:
        log.warning("pattern strip is shorter than the canvas (%dpx < "
                    "%dpx); it will repeat vertically", img.height,
                    cfg.height)
    return img


def save_png(img: Image.Image, path: Path, dpi: int | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    kwargs = {"dpi": (dpi, dpi)} if dpi else {}
    img.save(path, **kwargs)
    log.info("wrote %s (%dx%d)", path, img.width, img.height)


# -------------------------------------------------------------- subcommands

def cmd_depth_exr(args) -> int:
    import depth_prep
    exr = require_file(args.exr, "EXR file")
    if not (0.0 <= args.eq <= 1.0):
        raise ToolError("--eq must be in [0, 1]")
    if args.gamma <= 0:
        raise ToolError("--gamma must be > 0")
    z = depth_prep.extract_z(exr)
    mask = depth_prep.object_mask(z)
    if mask.sum() == 0:
        raise ToolError("no object pixels found in the EXR depth pass")
    log.info("object coverage %.1f%%", mask.mean() * 100)
    relief = depth_prep.condition(z, mask, args.eq, args.gamma, args.sigma)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(out), (relief * 65535).astype(np.uint16)):
        raise ToolError(f"failed to write {out}")
    log.info("wrote %s (16-bit, %dx%d)", out, relief.shape[1],
             relief.shape[0])
    return EXIT_OK


def cmd_depth_text(args) -> int:
    import build_text_depthmap as btd
    if not args.text.strip():
        raise ToolError("empty text")
    if not (0.0 < args.plane <= 1.0):
        raise ToolError("--plane must be in (0, 1]")
    if not (0.05 <= args.fill <= 0.95):
        raise ToolError("--fill must be in [0.05, 0.95]")
    lines = args.text.split("|")
    mask = btd.render_text_mask(lines, args.fill)
    if mask.sum() == 0:
        raise ToolError("text rendered to an empty mask")
    dist = cv2.distanceTransform((mask > 0.5).astype(np.uint8),
                                 cv2.DIST_L2, 5)
    stroke_w = 2 * float(np.percentile(dist[dist > 0], 75))
    bevel_px = max(3, int(stroke_w * args.bevel_frac))
    log.info("stroke ~%.0fpx, bevel %dpx, coverage %.1f%%", stroke_w,
             bevel_px, mask.mean() * 100)
    depth = btd.bevel(mask, bevel_px, args.plane)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(out), (depth * 65535).astype(np.uint16)):
        raise ToolError(f"failed to write {out}")
    log.info("wrote %s", out)
    return EXIT_OK


def cmd_pattern(args) -> int:
    import build_pattern_strip as bps
    cfg = resolve_config(args)
    if not (0.0 <= args.wash_flatten <= 1.0):
        raise ToolError("--wash-flatten must be in [0, 1]")
    strip = bps.build_strip(cfg, args.speckle, args.seed,
                            args.wash_flatten)
    dead = bps.contrast_audit(strip, res_scale=cfg.width / 1800.0)
    if dead > 0.05:
        log.warning("%.1f%% of the strip is low-contrast; fusion will be "
                    "weak there (raise --speckle)", dead * 100)
    save_png(Image.fromarray(strip), Path(args.output))
    return EXIT_OK


def cmd_render(args) -> int:
    cfg = resolve_config(args)
    depth_path = require_file(args.depth, "depth image")
    pattern_path = require_file(args.pattern, "pattern strip")
    depth = load_depth_image(depth_path, args.invert, args.autorange)
    depth = fit_to_canvas(depth, cfg)
    pattern = load_pattern(pattern_path, cfg, args.strict)
    img = render_stereogram(depth, pattern, cfg)
    save_png(img, Path(args.output), dpi=cfg.dpi)
    return EXIT_OK


def cmd_verify(args) -> int:
    from verify_stereogram import verify
    img = require_file(args.image, "stereogram")
    depth = None
    if args.depth:
        dp = require_file(args.depth, "reference depth")
        if dp.suffix == ".npy":
            depth = str(dp)
        else:
            # Normalize through our own loader: verify_stereogram's PNG
            # path uses PIL convert("L"), which CLIPS 16-bit sources
            # (values > 255 flatten to white) instead of rescaling.
            arr = load_depth_image(dp, invert=False, autorange=False)
            tmp = Path(tempfile.mkdtemp()) / "ref_depth.npy"
            np.save(tmp, arr)
            depth = str(tmp)
    prefix = args.out_prefix or str(Path(tempfile.mkdtemp()) / "verify")
    metrics = verify(str(img), args.smax, args.mu, depth, prefix)

    failures = []
    if args.min_corr is not None:
        got = metrics.get("depth_corr")
        if got is None:
            failures.append("--min-corr set but no --depth supplied")
        elif not (got >= args.min_corr):
            failures.append(f"depth_corr {got:.3f} < {args.min_corr}")
    if args.min_iou is not None:
        got = metrics.get("silhouette_iou")
        if got is None:
            failures.append("--min-iou set but no --depth supplied")
        elif not (got >= args.min_iou):
            failures.append(f"silhouette_iou {got:.3f} < {args.min_iou}")
    if args.max_dead is not None and \
            metrics["dead_contrast_frac"] > args.max_dead:
        failures.append(f"dead_contrast {metrics['dead_contrast_frac']:.4f}"
                        f" > {args.max_dead}")
    if failures:
        for f in failures:
            log.error("GATE FAILED: %s", f)
        return EXIT_GATE
    log.info("all gates passed")
    return EXIT_OK


def cmd_selftest(args) -> int:
    """Synthetic end-to-end: random-dot pattern + known depth -> render ->
    decode -> assert. No repo assets touched."""
    from verify_stereogram import local_ncc_disparity, sep_to_depth
    cfg = replace(PRESETS["screen"], name="selftest")
    h, w = cfg.height, cfg.width
    yy, xx = np.mgrid[0:h, 0:w]
    rr = np.sqrt((xx - w * 0.5) ** 2 + (yy - h * 0.5) ** 2) / (h * 0.3)
    depth = np.sqrt(np.clip(1 - rr ** 2, 0, 1)).astype(np.float32)

    rng = np.random.default_rng(11)
    pat = Image.fromarray(
        rng.integers(0, 256, (h, cfg.s_max, 3), dtype=np.uint8))
    img = render_stereogram(depth, pat, cfg)

    gray = np.asarray(img.convert("L"))
    sep, score = local_ncc_disparity(
        gray, int(cfg.s_max * 0.8), cfg.s_max)
    z = sep_to_depth(sep, cfg.s_max, cfg.depth_gain)
    shift = (sep / 2).astype(np.int64)
    ys, xs = np.indices(z.shape)
    z_c = z[ys, np.clip(xs - shift, 0, w - 1)]
    valid = score > 0.6
    corr = float(np.corrcoef(z_c[valid], depth[valid])[0, 1])
    log.info("selftest decode corr %.4f (valid %.1f%%)", corr,
             valid.mean() * 100)
    if corr < 0.98:
        log.error("selftest FAILED: decode corr %.4f < 0.98", corr)
        return EXIT_GATE
    log.info("selftest passed")
    return EXIT_OK


def cmd_presets(args) -> int:
    for cfg in PRESETS.values():
        print(cfg.describe())
    return EXIT_OK


# --------------------------------------------------------------------- main

def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="stereogram.py",
        description=__doc__.split("\n\n")[0],
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-v", "--verbose", action="store_true")
    ap.add_argument("-q", "--quiet", action="store_true")
    sub = ap.add_subparsers(dest="command", required=True)

    p = sub.add_parser("depth-exr", help="EXR Z pass -> conditioned depth")
    p.add_argument("exr")
    p.add_argument("-o", "--output", required=True)
    p.add_argument("--eq", type=float, default=0.5)
    p.add_argument("--gamma", type=float, default=1.0)
    p.add_argument("--sigma", type=float, default=2.0)
    p.set_defaults(func=cmd_depth_exr)

    p = sub.add_parser("depth-text", help="text -> depth map")
    p.add_argument("text", help="lines separated by '|'")
    p.add_argument("-o", "--output", required=True)
    p.add_argument("--plane", type=float, default=0.8)
    p.add_argument("--fill", type=float, default=0.72)
    p.add_argument("--bevel-frac", type=float, default=0.18)
    p.set_defaults(func=cmd_depth_text)

    p = sub.add_parser("pattern", help="build a pattern strip")
    p.add_argument("-o", "--output", required=True)
    p.add_argument("--speckle", type=float, default=0.09)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--wash-flatten", type=float, default=0.75)
    add_geometry_args(p)
    p.set_defaults(func=cmd_pattern)

    p = sub.add_parser("render", help="depth + pattern -> stereogram")
    p.add_argument("depth")
    p.add_argument("pattern")
    p.add_argument("-o", "--output", required=True)
    p.add_argument("--invert", action="store_true",
                   help="flip depth polarity (white = far sources)")
    p.add_argument("--autorange", action="store_true",
                   help="stretch actual value range to [0,1]")
    p.add_argument("--strict", action="store_true",
                   help="error (not resize) on pattern/s_max mismatch")
    add_geometry_args(p)
    p.set_defaults(func=cmd_render)

    p = sub.add_parser("verify", help="decode + score a stereogram")
    p.add_argument("image")
    p.add_argument("--smax", type=int, default=None,
                   help="expected period (autodetected if omitted)")
    p.add_argument("--mu", type=float, default=0.25)
    p.add_argument("--depth", default=None,
                   help="reference depth image/npy for corr + IoU")
    p.add_argument("--out-prefix", default=None)
    p.add_argument("--min-corr", type=float, default=None)
    p.add_argument("--min-iou", type=float, default=None)
    p.add_argument("--max-dead", type=float, default=None)
    p.set_defaults(func=cmd_verify)

    p = sub.add_parser("selftest", help="end-to-end synthetic check")
    p.set_defaults(func=cmd_selftest)

    p = sub.add_parser("presets", help="list geometry presets")
    p.set_defaults(func=cmd_presets)
    return ap


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    level = (logging.DEBUG if args.verbose else
             logging.ERROR if args.quiet else logging.INFO)
    logging.basicConfig(level=level, format="%(levelname)s %(message)s")
    try:
        return args.func(args)
    except ToolError as e:
        log.error(str(e))
        return EXIT_ERROR
    except KeyboardInterrupt:
        log.error("interrupted")
        return EXIT_ERROR


if __name__ == "__main__":
    sys.exit(main())
