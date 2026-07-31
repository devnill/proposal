"""
Custom autostereogram (Magic Eye) generator.
Both the hidden depth image AND the visible cover-art texture are custom-built
here, rather than picking from a preset list.

v2 changes based on feedback:
  - Depth relief is now built from real distance-transform "domes" per hull
    component / per letter, so it reads as an actual 3D bevelled surface
    instead of flat cardboard cutouts.
  - "MARRY ME?" is now two lines.
  - The cover-art tile is much smaller and carries baked-in fine grain/star
    speckle noise, so repeats camouflage each other the way real magic-eye
    posters do, instead of one big icon per period.
  - Tile size is small relative to the eye-separation range, so several
    repeats fit across any given depth feature -- this is what actually
    fixes legibility (a single big icon per period gives your eyes almost no
    fine texture to lock onto).

Algorithm: continuous "phase accumulation" pattern-shift stereogram. For each
row, a texture x-coordinate accumulates at rate (tile_width / local_separation)
per output pixel. At the far plane the rate is 1 (undistorted tiling); where
depth pulls the separation smaller, the coordinate advances faster, smoothly
compressing the same tile content into fewer pixels -- this avoids the
copy-chain aliasing you get from naively doing out[x] = out[x - sep] against a
structured (non-random) tile.
"""

import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont, ImageFilter

W, H = 1600, 1200          # final image size
TILE = 180                   # cover-art period width, px
S_MAX = TILE                 # background (far) separation, px -- must equal
                              # the pattern's true horizontal period so the
                              # background renders undistorted
S_MIN = 130                  # nearest-point separation, px (pop-out amount)


# ----------------------------------------------------------------------------
# 1. Cover art: a procedural nebula/cloud texture, not a discrete icon.
#    Real magic-eye posters use a densely textured, mostly non-representational
#    pattern (closer to filtered noise than clip-art) so the repeat seams
#    camouflage well. We build one as a sum of 2D cosine waves with INTEGER
#    x-frequencies -- that makes it exactly periodic in x with period `tile_w`
#    (no seam when tiled), while still looking like organic nebula clouds.
#    A layer of star specks and fine per-pixel grain is added on top for the
#    "mostly looks like random noise" texture real posters have.
# ----------------------------------------------------------------------------
def _fourier_noise(tile_w, h, rng, n_modes=64, kx_max=30, beta=1.1, anisotropy=(0.2, 5.0)):
    """Turbulent, roughly-isotropic cloud/marble noise, exactly periodic in x
    (period = tile_w). Built from many independent random sinusoid modes
    (like value-noise/Perlin synthesis) rather than a handful of octaves, so
    it reads as genuine swirly turbulence -- lots of small round clumps at
    many scales -- instead of one or two dominant streaks.

    Since tile_w and h are very different sizes, picking kx and ky from the
    same numeric range (as a naive implementation would) makes blobs badly
    stretched vertically -- a kx of N over a narrow tile is a much shorter
    wavelength than a ky of N over the tall image. To get round-looking
    swirls (matching real magic-eye poster texture) we instead pick an
    actual spatial frequency from kx and derive ky to match it, in real
    pixels-per-cycle terms."""
    x = np.arange(tile_w)
    y = np.arange(h)
    X, Y = np.meshgrid(x, y)  # (h, tile_w)
    noise = np.zeros((h, tile_w), dtype=np.float64)
    for _ in range(n_modes):
        kx = rng.integers(1, kx_max)          # must be integer for exact x-period
        fx = kx / tile_w                       # cycles per pixel, x
        # log-uniform ratio so blob orientation varies widely (near-horizontal
        # through round through near-vertical) instead of one dominant
        # diagonal "brushed satin" direction
        ratio = 10 ** rng.uniform(np.log10(anisotropy[0]), np.log10(anisotropy[1]))
        fy = fx * ratio * rng.choice([-1, 1])
        ky = fy * h                            # back to "cycles across height" units
        phase = rng.uniform(0, 2 * np.pi)
        amp = 1.0 / kx ** beta
        noise += amp * np.cos(2 * np.pi * kx * X / tile_w + 2 * np.pi * ky * Y / h + phase)
    noise -= noise.min()
    noise /= noise.max() + 1e-9
    return noise


def _lerp_palette(t, stops):
    """t: (h,w) array in [0,1]. stops: list of (pos, (r,g,b))."""
    out = np.zeros(t.shape + (3,), dtype=np.float64)
    for (p0, c0), (p1, c1) in zip(stops[:-1], stops[1:]):
        mask = (t >= p0) & (t <= p1)
        span = max(p1 - p0, 1e-9)
        local = np.clip((t - p0) / span, 0, 1)
        for ch in range(3):
            out[..., ch] = np.where(mask, c0[ch] + (c1[ch] - c0[ch]) * local, out[..., ch])
    return out


def make_cover_pattern(tile_w=TILE, h=H, seed=11):
    """Matches the reference: a pink/magenta/purple nebula marble texture
    with dense fine white speckle -- abstract and busy enough to camouflage
    the depth seams, the way the real 1993 Star Trek TNG 'Romulan Encounter'
    Magic Eye poster's cover art does."""
    rng = np.random.default_rng(seed)

    structure = _fourier_noise(tile_w, h, rng, n_modes=64, kx_max=30, beta=1.1)
    tint = _fourier_noise(tile_w, h, rng, n_modes=28, kx_max=18, beta=1.25)

    # pink/magenta/purple nebula marble palette
    stops = [
        (0.00, (18, 8, 30)),
        (0.22, (55, 18, 60)),
        (0.45, (120, 25, 90)),
        (0.65, (185, 55, 120)),
        (0.82, (225, 110, 165)),
        (1.00, (250, 200, 220)),
    ]
    rgb = _lerp_palette(structure, stops)

    # tint modulation -- shifts some regions toward violet/rose so it isn't a
    # single clean gradient (more organic marbling, less "one big shape")
    violet = np.array([70, 30, 110])
    rose = np.array([160, 60, 90])
    tint_color = violet[None, None, :] * (1 - tint[..., None]) + rose[None, None, :] * tint[..., None]
    rgb = rgb * 0.80 + tint_color * 0.20

    # dense fine white star speckle, like the reference's sparkly texture
    star_rand = rng.random((h, tile_w))
    star_mask = star_rand > 0.986
    star_img = np.zeros((h, tile_w), dtype=np.float64)
    star_img[star_mask] = rng.uniform(140, 255, size=star_mask.sum())
    star_img = cv2.GaussianBlur(star_img, (3, 3), 0.5)
    rgb = np.clip(rgb + star_img[..., None] * np.array([0.95, 0.95, 1.0]), 0, 255)

    # fine per-pixel grain -- this is what makes it read as "mostly noise"
    # rather than a clean illustration, like real magic-eye cover art
    grain = rng.normal(0, 12, size=rgb.shape)
    rgb = np.clip(rgb + grain, 0, 255).astype(np.uint8)

    return Image.fromarray(rgb, mode="RGB")


# ----------------------------------------------------------------------------
# 2. Depth maps (hidden images), built as real domed/bevelled relief via
#    distance transforms rather than flat plateaus.
#    0 = far/background, 1 = nearest/pops out.
# ----------------------------------------------------------------------------
def _dome(mask, height):
    """Distance-transform 'dome': tallest at the medial axis, tapering
    smoothly to 0 at the mask edge -- reads as a genuinely rounded 3D
    surface rather than a flat cutout."""
    dist = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    m = dist.max()
    if m < 1e-6:
        return np.zeros_like(dist, dtype=np.float32)
    return (dist / m).astype(np.float32) * height


def make_text_depthmap(lines, w, h):
    depth_img = Image.new("L", (w, h), 0)
    d = ImageDraw.Draw(depth_img)
    font = None
    for path in [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/google-fonts/Poppins-Bold.ttf",
    ]:
        try:
            font = ImageFont.truetype(path, 170)
            break
        except Exception:
            continue
    if font is None:
        font = ImageFont.load_default()

    line_bboxes = [d.textbbox((0, 0), line, font=font) for line in lines]
    line_h = max(b[3] - b[1] for b in line_bboxes)
    gap = int(line_h * 0.35)
    total_h = line_h * len(lines) + gap * (len(lines) - 1)
    y = (h - total_h) / 2
    for line, bbox in zip(lines, line_bboxes):
        tw = bbox[2] - bbox[0]
        x = (w - tw) / 2 - bbox[0]
        d.text((x, y - bbox[1]), line, fill=255, font=font)
        y += line_h + gap

    mask = np.asarray(depth_img, dtype=np.uint8)
    bevel_radius = 20.0
    dist = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    clipped = np.minimum(dist, bevel_radius) / bevel_radius
    base = 0.30
    relief = np.where(mask > 0, base + clipped * (1 - base), 0.0).astype(np.float32)
    relief = cv2.GaussianBlur(relief, (3, 3), 0.8)
    return relief


def make_enterprise_depthmap(w, h):
    """Simplified top-down Galaxy-class silhouette -- saucer, neck,
    engineering hull, pylons and two nacelles -- each rendered as its own
    domed surface via distance transform, then combined by taking the
    nearest (tallest) surface at every pixel."""
    cx = w / 2

    def mask_from(draw_fn):
        m = np.zeros((h, w), dtype=np.uint8)
        draw_fn(m)
        return m

    saucer_cy = h * 0.34
    saucer_rx, saucer_ry = w * 0.30, h * 0.155
    saucer_mask = mask_from(lambda m: cv2.ellipse(
        m, (int(cx), int(saucer_cy)), (int(saucer_rx), int(saucer_ry)), 0, 0, 360, 255, -1))

    neck_pts = np.array([
        [cx - w * 0.045, saucer_cy + saucer_ry * 0.55],
        [cx + w * 0.045, saucer_cy + saucer_ry * 0.55],
        [cx + w * 0.075, h * 0.56],
        [cx - w * 0.075, h * 0.56],
    ], dtype=np.int32)
    neck_mask = mask_from(lambda m: cv2.fillPoly(m, [neck_pts], 255))

    hull_cy = h * 0.66
    hull_rx, hull_ry = w * 0.10, h * 0.075

    def draw_hull(m):
        cv2.ellipse(m, (int(cx), int(hull_cy)), (int(hull_rx), int(hull_ry)), 0, 0, 360, 255, -1)
        cv2.rectangle(m, (int(cx - hull_rx), int(hull_cy - hull_ry * 0.55)),
                      (int(cx - hull_rx * 0.2), int(hull_cy + hull_ry * 0.55)), 255, -1)
        cv2.rectangle(m, (int(cx + hull_rx * 0.2), int(hull_cy - hull_ry * 0.55)),
                      (int(cx + hull_rx), int(hull_cy + hull_ry * 0.55)), 255, -1)
    hull_mask = mask_from(draw_hull)

    pylon_masks = []
    nacelle_masks = []
    for side in (-1, 1):
        px0 = cx + side * hull_rx * 0.55
        py0 = hull_cy - hull_ry * 0.3
        px1 = cx + side * w * 0.22
        py1 = h * 0.585
        pts = np.array([
            [px0, py0 - h * 0.012], [px1, py1 - h * 0.02],
            [px1, py1 + h * 0.02], [px0, py0 + h * 0.012],
        ], dtype=np.int32)
        pylon_masks.append(mask_from(lambda m, p=pts: cv2.fillPoly(m, [p], 255)))

        ncx, ncy = px1 + side * w * 0.02, py1
        nrx, nry = w * 0.115, h * 0.032
        nacelle_masks.append(mask_from(
            lambda m, c=(ncx, ncy), a=(nrx, nry): cv2.ellipse(
                m, (int(c[0]), int(c[1])), (int(a[0]), int(a[1])), 0, 0, 360, 255, -1)))

    components = [
        (saucer_mask, 1.00),
        (neck_mask, 0.55),
        (hull_mask, 0.80),
        (pylon_masks[0], 0.35), (pylon_masks[1], 0.35),
        (nacelle_masks[0], 0.90), (nacelle_masks[1], 0.90),
    ]

    composite = np.zeros((h, w), dtype=np.float32)
    for mask, height in components:
        composite = np.maximum(composite, _dome(mask, height))

    any_mask = np.zeros((h, w), dtype=bool)
    for mask, _ in components:
        any_mask |= mask > 0

    base = 0.30
    relief = np.where(any_mask, base + composite * (1 - base) / max(composite.max(), 1e-6), 0.0)
    relief = cv2.GaussianBlur(relief.astype(np.float32), (3, 3), 0.8)
    return relief


# ----------------------------------------------------------------------------
# 3. Core stereogram algorithm
# ----------------------------------------------------------------------------
def render_stereogram(depth, pattern_img, s_max=S_MAX, s_min=S_MIN):
    """Continuous 'phase accumulation' stereogram (see module docstring)."""
    h, w = depth.shape
    pat = np.asarray(pattern_img.convert("RGB"), dtype=np.float32)
    ph, pw, _ = pat.shape

    sep = s_max - depth * (s_max - s_min)
    sep = np.clip(sep, s_min, s_max)
    rate = pw / sep  # (h, w)

    texcoord = np.cumsum(rate, axis=1) - rate[:, :1]  # exclusive cumsum per row
    col = np.mod(texcoord, pw)

    col0 = np.floor(col).astype(np.int64)
    col1 = (col0 + 1) % pw
    frac = (col - col0)[..., None]

    rows_idx = (np.arange(h) % ph)[:, None]
    rows_idx = np.broadcast_to(rows_idx, (h, w))

    p0 = pat[rows_idx, col0]
    p1 = pat[rows_idx, col1]
    out = p0 * (1 - frac) + p1 * frac

    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))


def autocorrelation_period(gray_row, max_lag=200, min_lag=20):
    row = gray_row.astype(np.float64)
    row -= row.mean()
    best_lag, best_score = 0, -1e18
    for lag in range(min_lag, max_lag):
        a, b = row[:-lag], row[lag:]
        denom = np.linalg.norm(a) * np.linalg.norm(b) + 1e-9
        score = np.dot(a, b) / denom
        if score > best_score:
            best_score, best_lag = score, lag
    return best_lag, best_score


if __name__ == "__main__":
    import sys
    outdir = sys.argv[1] if len(sys.argv) > 1 else "."

    pattern = make_cover_pattern(TILE)
    pattern.save(f"{outdir}/cover_art_tile.png")

    depth_ship = make_enterprise_depthmap(W, H)
    Image.fromarray((depth_ship * 255).astype(np.uint8)).save(f"{outdir}/depthmap_enterprise.png")
    ship_stereo = render_stereogram(depth_ship, pattern)
    ship_stereo.save(f"{outdir}/stereogram_enterprise_d.png")

    depth_text = make_text_depthmap(["MARRY", "ME?"], W, H)
    Image.fromarray((depth_text * 255).astype(np.uint8)).save(f"{outdir}/depthmap_marryme.png")
    text_stereo = render_stereogram(depth_text, pattern)
    text_stereo.save(f"{outdir}/stereogram_marry_me.png")

    for name, img, depth in [("Enterprise-D", ship_stereo, depth_ship),
                              ("MARRY ME?", text_stereo, depth_text)]:
        arr = np.asarray(img.convert("L"))
        bg_row = arr[10, :]
        bg_lag, bg_score = autocorrelation_period(bg_row)

        fg_rows_idx = np.where(depth.max(axis=1) > 0.5)[0]
        fg_y = fg_rows_idx[len(fg_rows_idx) // 2] if len(fg_rows_idx) else H // 2
        fg_row_depth = depth[fg_y, :]
        fg_cols = np.where(fg_row_depth > 0.5)[0]
        fg_lag, fg_score = (None, None)
        if len(fg_cols) > 40:
            seg = arr[fg_y, fg_cols[0]:fg_cols[-1]]
            if len(seg) > 150:
                fg_lag, fg_score = autocorrelation_period(seg)

        print(f"[{name}] background period ~{bg_lag}px (expect ~{S_MAX}), "
              f"foreground period ~{fg_lag}px (expect ~{S_MIN}) "
              f"scores bg={bg_score:.2f} fg={fg_score}")
