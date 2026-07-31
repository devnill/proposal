"""Automated stereogram verification: decode the disparity field back out
of a finished stereogram and compare it to the intended depth map.

Method: for each candidate separation s in a search range, compute a local
normalized cross-correlation map between the image and itself shifted by s
(box-filtered products -- the standard fast local-NCC trick). The decoded
separation at each pixel is the argmax over s; separation converts back to
depth by inverting the renderer's separation formula. If the hidden image
is actually present and sharp, the decoded depth shows it; if fusion
content is weak (low pattern contrast, smeared texture), the decode is
noisy exactly where a viewer would struggle.

Also reports:
- background period (autocorrelation of a background row; must equal s_max)
- local-contrast map (flags dead regions the eye can't lock onto)
- silhouette IoU between decoded foreground and the depth map's mask

CLI:
  python3 verify_stereogram.py IMAGE --smax 120 [--mu 0.25]
      [--depth path.npy] [--out-prefix P] [--search-lo 0.75]
If --smax is omitted, it is estimated by autocorrelation.
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent


def local_ncc_disparity(gray: np.ndarray, s_lo: int, s_hi: int,
                        win: int = 15) -> tuple[np.ndarray, np.ndarray]:
    """Per-pixel argmax-NCC separation in [s_lo, s_hi].

    Returns (sep, score): sep[y, x] is the separation of the pair CENTERED
    near x + sep/2; score is the winning NCC value. Uses box-filtered
    moments so each candidate separation is O(HW).
    """
    g = gray.astype(np.float32)
    h, w = g.shape
    best_score = np.full((h, w), -2.0, dtype=np.float32)
    best_sep = np.zeros((h, w), dtype=np.float32)
    ksize = (win, win)

    mu_g = cv2.blur(g, ksize)
    var_g = cv2.blur(g * g, ksize) - mu_g * mu_g
    np.maximum(var_g, 1e-6, out=var_g)

    for s in range(s_lo, s_hi + 1):
        a = g[:, : w - s]
        b = g[:, s:]
        mu_a = mu_g[:, : w - s]
        mu_b = mu_g[:, s:]
        cov = cv2.blur(a * b, ksize) - mu_a * mu_b
        ncc = cov / np.sqrt(var_g[:, : w - s] * var_g[:, s:])
        better = ncc > best_score[:, : w - s]
        bs = best_score[:, : w - s]
        bp = best_sep[:, : w - s]
        bs[better] = ncc[better]
        bp[better] = s
        del cov, ncc, better
    return best_sep, best_score


def sep_to_depth(sep: np.ndarray, s_max: float, mu: float) -> np.ndarray:
    """Invert s(z) = s_max * 2(1 - mu z)/(2 - mu z)."""
    r = np.clip(sep / s_max, 1e-3, None)
    z = (2.0 - 2.0 * r) / (mu * (2.0 - r))
    return np.clip(z, 0.0, 1.0)


def estimate_period(gray: np.ndarray, lo: int = 30, hi: int = 900) -> int:
    """Dominant horizontal period via mean row autocorrelation."""
    g = gray.astype(np.float64)
    g = g - g.mean(axis=1, keepdims=True)
    hi = min(hi, g.shape[1] // 3)
    best_lag, best = 0, -1e18
    for lag in range(lo, hi):
        a = g[:, :-lag]
        b = g[:, lag:]
        score = (a * b).sum() / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9)
        if score > best:
            best, best_lag = score, lag
    return best_lag


def local_contrast_map(gray: np.ndarray, win: int = 9) -> np.ndarray:
    g = gray.astype(np.float32)
    mu = cv2.blur(g, (win, win))
    var = cv2.blur(g * g, (win, win)) - mu * mu
    return np.sqrt(np.maximum(var, 0.0))


def verify(image_path: str, s_max: int | None, mu: float,
           depth_path: str | None, out_prefix: str,
           search_lo: float = 0.75, win: int = 15,
           max_decode_width: int = 2400) -> dict:
    img = Image.open(image_path).convert("L")
    scale = 1.0
    if img.width > max_decode_width:
        # Decode on a downscaled copy for speed; separations scale with it.
        scale = max_decode_width / img.width
        img = img.resize((max_decode_width, round(img.height * scale)),
                         Image.LANCZOS)
    gray = np.asarray(img)

    period_est = estimate_period(gray)
    if s_max is None:
        s_max_s = period_est
        print(f"estimated period (s_max) ~{period_est}px at decode scale")
    else:
        s_max_s = round(s_max * scale)
        print(f"s_max {s_max} -> {s_max_s} at decode scale "
              f"(autocorr estimate: {period_est}px)")

    s_lo = int(s_max_s * search_lo)
    sep, score = local_ncc_disparity(gray, s_lo, s_max_s, win=win)
    z = sep_to_depth(sep, s_max_s, mu)

    # Confidence-weighted preview: low-score regions shown dim.
    conf = np.clip((score - 0.5) / 0.5, 0, 1)
    zview = (np.clip(z, 0, 1) * 255).astype(np.uint8)
    Image.fromarray(zview).save(f"{out_prefix}_decode.png")
    Image.fromarray((conf * 255).astype(np.uint8)).save(
        f"{out_prefix}_confidence.png")

    contrast = local_contrast_map(gray)
    dead = float((contrast < 4.0).mean())

    metrics = {
        "period_est": period_est,
        "s_max_at_decode_scale": s_max_s,
        "mean_ncc_score": float(score.mean()),
        "dead_contrast_frac": dead,
    }

    if depth_path:
        d = np.load(depth_path) if depth_path.endswith(".npy") else \
            np.asarray(Image.open(depth_path).convert("L"),
                       dtype=np.float32) / 255.0
        d_img = Image.fromarray((d * 255).astype(np.uint8)).resize(
            (gray.shape[1], gray.shape[0]), Image.BILINEAR)
        d_s = np.asarray(d_img, dtype=np.float32) / 255.0

        # Decoded sep is reported at the LEFT pixel of the pair; recenter
        # by half the local separation for a fair comparison.
        shift = (sep / 2).astype(np.int64)
        ys, xs = np.indices(z.shape)
        xc = np.clip(xs - shift, 0, z.shape[1] - 1)
        z_c = z[ys, xc]

        valid = score > 0.6
        if valid.sum() > 1000:
            corr = float(np.corrcoef(z_c[valid].ravel(),
                                     d_s[valid].ravel())[0, 1])
        else:
            corr = float("nan")
        mask_d = d_s > 0.05
        mask_z = (z_c > 0.15) & valid
        inter = (mask_d & mask_z).sum()
        union = (mask_d | mask_z).sum()
        metrics["depth_corr"] = corr
        metrics["silhouette_iou"] = float(inter / max(union, 1))

        side = np.concatenate([
            (d_s * 255).astype(np.uint8),
            (np.clip(z_c, 0, 1) * 255).astype(np.uint8)], axis=1)
        Image.fromarray(side).save(f"{out_prefix}_decode_vs_depth.png")

    for k, v in metrics.items():
        print(f"{k}: {v}")
    return metrics


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("--smax", type=int, default=None)
    ap.add_argument("--mu", type=float, default=0.25)
    ap.add_argument("--depth", default=None)
    ap.add_argument("--out-prefix", default="verify")
    ap.add_argument("--search-lo", type=float, default=0.75)
    ap.add_argument("--win", type=int, default=15)
    args = ap.parse_args()
    verify(args.image, args.smax, args.mu, args.depth, args.out_prefix,
           search_lo=args.search_lo, win=args.win)
