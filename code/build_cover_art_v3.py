"""
Chunk 1, v3 -- see PLAN.md for the reasoning.

Two independent layers, built from real NASA photos:
  1. A non-periodic, full-canvas LOW-FREQUENCY color wash (broad color
     regions only, no shapes) -- doesn't need to tile since it varies far
     slower than the repeat period.
  2. A small, seamlessly 2D-tileable HIGH-FREQUENCY detail swatch (fine
     grain/sparkle only, mid-frequency shapes removed) -- this is what
     actually repeats across the poster, many times.
They're combined additively so color shows through the sparkle, matching how
the "Lift Off" reference reads.
"""
import sys
import math
import numpy as np
import cv2
from PIL import Image, ImageOps

SRC_DIR = "/sessions/compassionate-charming-albattani/mnt/stereogram"
OUT_DIR = "/sessions/compassionate-charming-albattani/mnt/outputs"

FULL = "--full" in sys.argv
POSTER_W, POSTER_H = (7200, 5400) if FULL else (1800, 1350)
# Repeat count is fixed (not tile pixel size) so "more repeats" == smaller,
# subtler tiles -- previously TILE_PX was a hardcoded pixel value (900/225),
# which meant the physical repeat size was implicitly tied to whichever
# resolution we rendered at. Fixing REPS_X/REPS_Y and deriving TILE_PX from
# it keeps the physical tile size consistent and lets us directly dial "how
# subtle is the repeat" by raising the rep count.
# REPS_Y is no longer used to tile vertically (see build_detail_strip --
# the poster only repeats horizontally now, matching how real Magic Eye
# references actually look). REPS_X alone now controls how wide one
# horizontal repeat is. Lowered from 24 (then 10) to 8: the user flagged
# both that the tiled unit still looked like "a small image being
# repeated" (real references show a lot of discernible form from the
# source photos, which needs more room per repeat) AND separately that the
# repeat frequency itself looked higher than on actual posters. A wider
# tile means more real content fits in one repeat and fewer repeats fit
# across the poster, addressing both points together. Pairs with widening
# the retained frequency band below so actual recognizable nebula
# structure shows through instead of being filtered into abstract texture.
REPS_X = 12
TILE_PX = POSTER_W // REPS_X
# Baseline pixel-resolution scale (independent of tile size): fixed-physical
# -size features like the fine speckle dot radius should scale with how many
# pixels-per-inch we're actually rendering at, not with the tile size.
RES_SCALE = POSTER_W / 1800.0
DTYPE = np.float32


def _cover_crop(pil, tw, th, seed=0):
    """Cover-crop to the target aspect, but offset off-center (randomly, per
    source) rather than always centered -- nebula photos tend to have their
    brightest core near their own center, and centering every source's crop
    stacks those bright cores together, producing an artificial-looking
    radial "spotlight" in the wash instead of an organic diagonal drift."""
    sw, sh = pil.size
    src_aspect, dst_aspect = sw / sh, tw / th
    rng = np.random.default_rng(seed)
    if src_aspect > dst_aspect:
        new_w = int(sh * dst_aspect)
        slack = sw - new_w
        x0 = int(rng.uniform(0, slack)) if slack > 0 else 0
        return pil.crop((x0, 0, x0 + new_w, sh))
    new_h = int(sw / dst_aspect)
    slack = sh - new_h
    y0 = int(rng.uniform(0, slack)) if slack > 0 else 0
    return pil.crop((0, y0, sw, y0 + new_h))


def _blur_broad(arr, w, h, blur_frac, mid=220):
    """Apply a very broad Gaussian blur (huge kernel radius, a large
    fraction of the canvas) cheaply, by blurring at a small intermediate
    resolution and upsampling back, instead of running the huge kernel
    directly on the full poster canvas.

    At full poster resolution (7200x5400) a blur_frac of ~0.2 means a
    ~1000px-wide kernel run directly on 39M pixels -- this was taking
    10-25 SECONDS PER CALL and was the actual reason `--full` renders were
    timing out (not the per-segment detail work, which is fast). The input
    here is always something that was already upsampled from a handful of
    samples (a 5x4 photo average, or white noise), so it has no real
    high-frequency content to begin with -- blurring a small proxy and
    upsampling is visually indistinguishable but orders of magnitude
    cheaper."""
    mid_h = max(3, round(mid * h / w))
    small = cv2.resize(arr, (mid, mid_h), interpolation=cv2.INTER_AREA)
    ksize = int(min(mid, mid_h) * blur_frac) | 1
    small = cv2.GaussianBlur(small, (ksize, ksize), 0)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)


def smooth_noise_field(w, h, seed, down=6, blur_frac=0.18):
    """A slow, non-periodic 2D field in [0, 1] -- same "downsample white
    noise then blow it back up with blur" trick as color_wash, but starting
    from pure random noise instead of a photo, since this is used purely as
    a spatial blend weight / envelope, not as visible color itself."""
    rng = np.random.default_rng(seed)
    down_h = max(3, round(down * h / w))
    small = rng.uniform(0, 1, (down_h, down)).astype(np.float32)
    big = cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)
    big = _blur_broad(big, w, h, blur_frac)
    big -= big.min()
    big /= max(big.max(), 1e-6)
    return big


def color_wash(paths, w, h, down=5, blur_frac=0.16):
    """Broad, non-periodic color field: blend several sources, each reduced
    to just a handful of samples across the width, so no single photo's own
    panel/shape structure survives -- only very coarse color drift."""
    acc = np.zeros((h, w, 3), dtype=DTYPE)
    for i, path in enumerate(paths):
        pil = ImageOps.exif_transpose(Image.open(path).convert("RGB"))
        pil = _cover_crop(pil, w, h, seed=i + 1)
        down_h = max(3, round(down * h / w))
        small = pil.resize((down, down_h), Image.BILINEAR)
        big = small.resize((w, h), Image.BICUBIC)
        acc += np.asarray(big, dtype=DTYPE)
    acc /= len(paths)
    acc = _blur_broad(acc, w, h, blur_frac)
    return acc


def periodic_smooth_decompose(u):
    """Moisan's periodic-plus-smooth decomposition: exactly removes the
    cross-boundary discontinuity so the periodic component tiles seamlessly,
    without the ad-hoc blending artifacts (lattice/cross patterns) a manual
    offset-and-blend produces. Operates per-channel."""
    h, w = u.shape[:2]
    v = np.zeros_like(u)
    v[0, :] = u[-1, :] - u[0, :]
    v[-1, :] += u[0, :] - u[-1, :]
    v[:, 0] += u[:, -1] - u[:, 0]
    v[:, -1] += u[:, 0] - u[:, -1]

    fy = np.cos(2 * np.pi * np.arange(h) / h)[:, None]
    fx = np.cos(2 * np.pi * np.arange(w) / w)[None, :]
    denom = 2 * fx + 2 * fy - 4
    denom[0, 0] = 1.0  # avoid divide-by-zero; DC term fixed separately

    out = np.zeros_like(u)
    for c in range(u.shape[2]) if u.ndim == 3 else range(1):
        chan = u[..., c] if u.ndim == 3 else u
        vhat = np.fft.fft2(v[..., c] if u.ndim == 3 else v)
        shat = vhat / denom
        shat[0, 0] = 0.0
        s = np.real(np.fft.ifft2(shat))
        p = chan - s
        if u.ndim == 3:
            out[..., c] = p
        else:
            out = p
    return out


def make_seamless_x(arr, blend_frac=0.22):
    """Horizontal-only seamless tiling via the classic roll-then-blend
    technique (same idea as a GIMP "make seamless" filter), replacing the
    earlier `periodic_smooth_decompose_x` FFT approach.

    That FFT approach divides by `2*cos(2*pi*k/w) - 2` per row independently
    -- for small non-zero k this denominator is very close to zero (its
    magnitude only depends on how close k is to 0, not on row content), so
    any energy the input has at low horizontal frequencies gets massively
    amplified. Direct inspection of a single tile before/after this step
    showed it was injecting strong, sharp vertical banding that wasn't in
    the source crop at all. The full 2D version doesn't suffer this nearly
    as badly since its denominator only vanishes when BOTH kx and ky are
    near zero -- a much narrower, better-conditioned singularity -- but
    plain 1D per-row division doesn't have that protection.

    Roll-and-blend sidesteps the numerics entirely: shift the tile by half
    its width so the original left/right edges meet in the middle, then
    cosine cross-fade across that seam using the two mirrored copies of the
    texture immediately on either side of it. For a band-passed, roughly
    stationary texture (no strong straight edges crossing the fold) a local
    mirror blend is visually seamless and introduces no new frequency
    content, unlike an FFT correction term with global support."""
    h, w = arr.shape[:2]
    shift = w // 2
    rolled = np.roll(arr, shift, axis=1)
    band = max(2, int(w * blend_frac))
    c = w // 2
    lo = max(0, c - band // 2)
    hi = min(w, lo + band)
    seg = rolled[:, lo:hi].copy()
    ramp = np.linspace(0, 1, hi - lo)[None, :, None]
    ramp = 0.5 - 0.5 * np.cos(ramp * np.pi)
    # cross-fade the seam band with its own mirror: at the exact center
    # (the fold) both sides are weighted equally; moving away from center,
    # each pixel is pulled back toward its own original value, so the
    # blend's influence tapers off by the band edges (where content is
    # already continuous, having come from deep inside the original tile).
    mirrored = seg[:, ::-1]
    rolled[:, lo:hi] = seg * (1 - ramp) + mirrored * ramp
    return np.roll(rolled, -shift, axis=1)


def periodic_smooth_decompose_x(u, max_amp=40.0):
    """Horizontal-only version of Moisan's periodic-plus-smooth
    decomposition: removes the LEFT-RIGHT wraparound discontinuity, per row
    independently, without touching row-to-row (vertical) continuity.

    The full 2D `periodic_smooth_decompose` solves for periodicity in BOTH
    x and y, since it assumes the tile will be tiled in a 2D grid. But
    `build_detail_strip` only tiles horizontally -- each tile's TOP and
    BOTTOM edges are never wrapped against anything, they're cross-faded
    into different neighboring content instead. Direct inspection confirmed
    the full 2D version's y-direction correction was concentrated at every
    tile's top/bottom rows, and stacking tiles vertically turned that into a
    visible bright horizontal line at every segment seam.

    Two earlier attempts at this x-only version both had real bugs, found by
    direct inspection each time: dividing straight through
    `2*cos(2*pi*k/w) - 2` (very close to zero for small non-zero k) blew up
    into strong vertical banding; then, trying to avoid that by simply
    DROPPING the correction for the lowest few frequencies left the
    left/right edges under-corrected at exactly those frequencies -- which
    showed up as a visible vertical seam every time the tile repeated
    horizontally (the very thing this function exists to prevent). Fixed
    properly with Tikhonov/Wiener-style damped division:
    `shat = vhat * denom / (denom**2 + eps)` instead of `vhat / denom`. This
    still fully corrects frequencies where the denominator is well-behaved,
    but smoothly (not abruptly) tapers the correction near denom=0 rather
    than blowing up OR zeroing out -- `eps` is chosen so the correction's
    peak amplification is capped at `max_amp` instead of being unbounded."""
    h, w = u.shape[:2]
    v = np.zeros_like(u)
    v[:, 0] += u[:, -1] - u[:, 0]
    v[:, -1] += u[:, 0] - u[:, -1]

    fx = np.cos(2 * np.pi * np.arange(w) / w)[None, :]
    denom = 2 * fx - 2
    # Tikhonov damping: peak of |denom|/(denom**2+eps) is 1/(2*sqrt(eps)),
    # attained at |denom| = sqrt(eps) -- solve for eps so that peak equals
    # max_amp, capping worst-case amplification instead of hard-cutting
    # frequencies outright (which is what left the vertical seam last time).
    eps = 1.0 / (4.0 * max_amp * max_amp)

    out = np.zeros_like(u)
    for c in range(u.shape[2]) if u.ndim == 3 else range(1):
        chan = u[..., c] if u.ndim == 3 else u
        vchan = v[..., c] if u.ndim == 3 else v
        vhat = np.fft.fft(vchan, axis=1)
        shat = vhat * denom / (denom * denom + eps)
        s = np.real(np.fft.ifft(shat, axis=1))
        p = chan - s
        if u.ndim == 3:
            out[..., c] = p
        else:
            out = p
    return out


_SCORE_CACHE = {}


def _detail_score_map(path, win_px, macro_penalty):
    """The expensive part of best_detail_crop (load + blur + score the
    FULL source image) depends only on (path, win_px, macro_penalty), never
    on `seed` -- seed only changes which local-max candidate gets picked.
    build_detail_strip calls best_detail_crop once per vertical segment per
    source (dozens of times), and reloading/reblurring the same multi-
    megapixel source image from scratch every time was the reason the
    --full render (300px tiles, ~20 segments) was timing out. Caching this
    keyed by (path, win_px, macro_penalty) cuts it down to one load+blur per
    distinct source."""
    key = (path, win_px, macro_penalty)
    cached = _SCORE_CACHE.get(key)
    if cached is not None:
        return cached

    pil = Image.open(path).convert("RGB")
    pil = ImageOps.exif_transpose(pil)
    arr = np.asarray(pil)
    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY).astype(np.float32)
    h, w = gray.shape
    win = min(win_px, h, w)

    fine = np.abs(gray - cv2.GaussianBlur(gray, (0, 0), 1.5))
    macro = np.abs(cv2.GaussianBlur(gray, (0, 0), 1.5) - cv2.GaussianBlur(gray, (0, 0), 20))
    fine_energy = cv2.boxFilter(fine, -1, (win, win), normalize=True)
    macro_energy = cv2.boxFilter(macro, -1, (win, win), normalize=True)

    # Also avoid crops containing a near-saturated pixel -- Hubble images
    # like Pillars of Creation have bright stars with diffraction-spike
    # artifacts (thin, very high-contrast lines from the telescope optics).
    # Those spikes survive essentially any frequency filtering and, once
    # tiled hundreds of times, read as an obvious repeating "blocky" motif.
    # A thin spike doesn't trip the macro-edge penalty above (that's tuned
    # for broad edges), so it needs its own guard.
    hot_thresh = np.percentile(gray, 99.5)
    hot = (gray > hot_thresh).astype(np.float32)
    hot_energy = cv2.boxFilter(hot, -1, (win, win), normalize=False)

    score = fine_energy - macro_penalty * macro_energy - 500.0 * hot_energy
    _SCORE_CACHE[key] = (pil, score, win)
    return pil, score, win


def best_detail_crop(path, win_px, macro_penalty=1.5, seed=0):
    """Find a window that's rich in fine speckle (stars/grain) but does NOT
    cross a strong macro edge (a nebula pillar silhouette, a dust-lane
    boundary). Raw Laplacian energy alone prefers sharp edges just as much as
    fine texture, which is exactly wrong here: a strong edge produces ringing
    in the band-pass step later, and that ringing survives as a visible line
    once tiled. So score = fine-scale energy minus a penalty for mid/macro
    edge energy nearby.

    win_px is specified in the SOURCE image's native pixels (not a fraction)
    so callers can size the crop to avoid upsampling blur/blockiness -- pick
    win_px close to (or larger than) the final tile size."""
    pil, score, win = _detail_score_map(path, win_px, macro_penalty)
    h, w = score.shape

    # `seed` used to only jitter the search grid's STARTING offset by up to
    # one grid step (a few percent of the image) -- since argmax over the
    # whole grid is dominated by wherever the single best-scoring window is,
    # nearly every seed still converged on that same global-best window.
    # With only 2 sources round-robining across ~11 segments, that meant
    # roughly every-other segment was cropping the literal same region of
    # the same photo, producing an obvious "A/B/A/B" repeat down the poster
    # -- exactly the "repeating patterns vertically are pretty obvious"
    # complaint. Fixed by collecting the top-N distinct local maxima
    # (non-max suppressed so they're spread across different regions of the
    # image, not clustered around the single global peak) and using `seed`
    # to choose among them, so different segments genuinely land on
    # different content from the same source instead of the same crop.
    step = max(1, win // 6)
    candidates = []  # (score, y, x)
    for y in range(0, max(1, h - win), step):
        for x in range(0, max(1, w - win), step):
            candidates.append((score[y + win // 2, x + win // 2], y, x))
    candidates.sort(key=lambda c: -c[0])

    if not candidates:
        # source too small relative to win (e.g. a sliced composite panel)
        # to search at all -- just center-crop what's there.
        y, x = 0, 0
    else:
        min_sep = win // 2
        chosen = []
        for s, y, x in candidates:
            if all(abs(y - cy) > min_sep or abs(x - cx) > min_sep for _, cy, cx in chosen):
                chosen.append((s, y, x))
            if len(chosen) >= 12:
                break
        if not chosen:
            chosen = candidates[:1]
        rng = np.random.default_rng(seed)
        _, y, x = chosen[int(rng.integers(0, len(chosen)))]
    return pil.crop((x, y, x + win, y + win))


def detail_tile(paths, tile_px, lo_radius=None, hi_radius=None, margin_frac=0.25, seed=0):
    """Band-pass the busiest crop of a source photo, keeping genuine
    MID-SCALE structure (nebula wisps/filaments/curls) rather than reducing
    everything to per-pixel grain.

    Earlier iteration over-corrected: comparing against a real poster showed
    the reference tile has clearly visible, somewhat-large repeating shapes
    (scalloped/wave forms) -- it's fine, even expected, for the repeat to be
    noticeable, as long as there's no hard seam. Stripping the tile down to
    pure fine speckle produced flat, lifeless "TV static" instead of the
    fabric-print-like look real Magic Eye backgrounds have. So hi_radius is
    now a large fraction of the tile size (keeps most structure, only
    removes the near-DC average) instead of a handful of pixels."""
    # lo_radius is a fixed PHYSICAL feature size (fine grain), so it scales
    # with RES_SCALE (pixels-per-inch we're actually rendering at) -- not
    # with tile_px, since tile size and grain size are independent controls.
    # Getting this conflated previously caused the full-res render (more
    # pixels-per-inch) to look nothing like the preview once viewed at the
    # same physical size.
    #
    # Kept small (near-zero) rather than the earlier 1.0*RES_SCALE: that
    # extra blur was quietly smoothing away crisp fine detail before the
    # band-pass even ran, which is part of why the last iteration looked
    # soft/low-fidelity at native resolution instead of crisp.
    if lo_radius is None:
        lo_radius = 0.4 * RES_SCALE
    if hi_radius is None:
        # Widened a lot from 0.09 -- that was tuned to suppress "blockiness"
        # by filtering almost everything down to abstract fine texture, but
        # the user's direct comparison to reference images asked for the
        # opposite: real, discernible form from the source photos should
        # show through, not be filtered away. This keeps genuine nebula
        # structure (dust lanes, cloud shapes) intact; only the broadest,
        # near-DC average gets removed.
        hi_radius = tile_px * 0.30
    margin = int(tile_px * margin_frac)
    big = tile_px + 2 * margin

    # ONE source per tile now, not an average of several. Averaging several
    # band-passed crops together (the previous approach) was specifically
    # to prevent any single source's standout feature from repeating as an
    # obvious landmark -- but it also washes out contrast and blurs away
    # the very "discernible form" we now want. Variety across the poster
    # instead comes from build_detail_strip using a DIFFERENT source photo
    # per vertical segment (round-robins through `paths`), so any given
    # repeat clearly shows real structure from one specific photo, while
    # different bands of the poster show different photos.
    path = paths[seed % len(paths)]
    # win_px close to `big` (mild downsample, not big*2) keeps more of
    # the source's native detail instead of averaging it away. macro_penalty
    # is lower than before (was 1.0) -- we now WANT some macro nebula
    # structure to survive, not just fine texture; the hot_energy guard in
    # best_detail_crop still screens out diffraction-spike artifacts.
    crop = best_detail_crop(
        path, win_px=int(big * 1.3), macro_penalty=0.4, seed=seed
    ).resize((big, big), Image.LANCZOS)
    arr = np.asarray(crop, dtype=DTYPE)
    fine = cv2.GaussianBlur(arr, (0, 0), lo_radius)
    coarse = cv2.GaussianBlur(arr, (0, 0), hi_radius)
    band = fine - coarse  # removes only the near-DC average; keeps real structure
    band = band[margin:margin + tile_px, margin:margin + tile_px]

    band = band * 1.3

    # soften only the most extreme outlier(s) -- a single freak-saturated
    # pixel could still dominate the tile's contrast even after the
    # best_detail_crop guard. Loosened from 2.2 to 3.2 std since we now
    # want genuine bright structure (a star cluster core, etc.) to read
    # clearly rather than being flattened.
    std = band.std()
    knee = 2.6 * std
    mag = np.abs(band)
    over = mag > knee
    band = np.where(over, np.sign(band) * (knee + (mag - knee) * 0.2), band)

    # Exact-ish seamless tiling, HORIZONTALLY ONLY, via a regularized 1D
    # Moisan decomposition (see periodic_smooth_decompose_x). History: the
    # full 2D version was reverted to earlier this session after a
    # numerically unstable 1D attempt caused vertical banding -- but the
    # full 2D version turned out to have its OWN visible defect (a bright
    # line at every tile top/bottom edge from its unneeded y-direction
    # correction, which showed up as a hard seam once tiles were stacked).
    # A roll+mirror blend was also tried and rejected (visible crease on
    # real macro structure). periodic_smooth_decompose_x with low-frequency
    # regularization is the version that avoids all three failure modes.
    seamless = periodic_smooth_decompose_x(band)
    return seamless


def build_detail_strip(paths, tile_px, poster_h, seam_frac=0.2):
    """Build a full-height strip (width=tile_px, height=poster_h) that's
    seamless HORIZONTALLY ONLY, with genuine variation from top to bottom --
    not a small tile repeated in both directions.

    This came from directly looking at real Magic Eye reference images
    (search results for "magic eye"): they clearly repeat at a small scale
    horizontally, but vertically the content changes freely -- sometimes in
    visible bands of different color/character, never a small repeating
    grid. A 2D-repeating tile (the previous architecture) is inherently more
    "blocky"/uniform than this, since it forces the same content to recur
    both across AND down the poster.

    Built by generating several independent horizontally-seamless square
    tiles (different crop per segment, via detail_tile's `seed`) and
    stacking them vertically with a cosine cross-fade at each junction so
    there's no hard seam between segments -- vertical seamlessness isn't
    needed since this strip is never tiled vertically."""
    seg_h = tile_px
    seam = int(seg_h * seam_frac)
    net_per_seg = seg_h - seam  # each segment after the first adds this many new rows
    # solve for n_segments so the stacked strip covers at least poster_h,
    # accounting for the overlap consumed by the cross-fade at each seam
    n_segments = max(1, math.ceil((poster_h - seg_h) / net_per_seg) + 1)

    segments = [detail_tile(paths, tile_px, seed=i + 1) for i in range(n_segments)]

    # Equalize each segment's brightness/contrast to a shared target before
    # cross-fading. Each segment is built from a DIFFERENT single source
    # photo (see detail_tile), so raw mean/std differ segment to segment --
    # the cosine cross-fade blends the pixel values smoothly, but if one
    # segment is simply darker/dimmer overall than its neighbor, the eye
    # still reads a hard line at the seam (a brightness step, not a
    # discontinuity in detail). This was masked previously by a harsher
    # contrast curve driving everything toward the clipped extremes; with
    # contrast toned down the underlying mismatch became visible. Normalize
    # each segment to zero mean / unit std, then rescale to the average std
    # across all segments, so neighboring segments meet at comparable
    # brightness and only their actual texture differs.
    # Match PER-CHANNEL mean and std (color balance), not just overall
    # luminance. Each segment is built from a DIFFERENT single source photo
    # (see detail_tile) -- e.g. the Eagle Nebula WISE image is olive/yellow-
    # toned while Pillars/Mountains of Creation are pink-gray -- so
    # consecutive segments can carry wildly different overall tints on top
    # of any brightness difference. A luminance-only mean/std match doesn't
    # touch that hue mismatch at all, and it becomes far more visible once
    # more of the original source hue is allowed through the later duotone
    # recolor (raising hue_keep for a more colorful result also lets this
    # per-segment tint clash through instead of it being washed out).
    target_mean = np.mean([seg.reshape(-1, 3).mean(axis=0) for seg in segments], axis=0)
    target_std = np.mean([seg.reshape(-1, 3).std(axis=0) for seg in segments], axis=0)
    target_std = np.maximum(target_std, 1e-6)
    for i, seg in enumerate(segments):
        seg_mean = seg.reshape(-1, 3).mean(axis=0)
        seg_std = np.maximum(seg.reshape(-1, 3).std(axis=0), 1e-6)
        segments[i] = (seg - seg_mean) * (target_std / seg_std) + target_mean

    # History on the seam blend, three prior attempts, each one replacing a
    # visible artifact with a different (smaller, but still visible) one:
    # hard-cut fine detail at a single row -> straight line; per-pixel noisy
    # threshold BAND -> a "rough" scratchy strip with its own hard start/
    # end; ramp-as-probability dissolve -> still visibly noisier than the
    # surrounding grain, because pixel-by-pixel selection between two
    # DIFFERENT decorrelated fine-detail fields is, definitionally, a
    # dithering operation, and dithering always looks grainier than either
    # source on its own, no matter how the selection probability is shaped.
    # All three were built on the assumption (from iteration 8) that
    # directly cross-fading the full segment content causes a "beat/
    # interference pattern" -- but that diagnosis was made before the ACTUAL
    # root cause of the original bad seam was found (a texture-type
    # mismatch between an infrared and two optical sources, fixed by
    # dropping that source entirely). With properly color/std-matched
    # segments from genuinely compatible sources, a plain cosine cross-fade
    # of the full segment content (no lo/hi split, no dithering) is worth
    # testing on its own merits rather than continuing to patch around a
    # workaround for a problem that may no longer apply.
    total_h = seg_h * n_segments - seam * (n_segments - 1)
    strip = np.zeros((total_h, tile_px, 3), dtype=DTYPE)
    y = 0
    for i, seg in enumerate(segments):
        if i == 0:
            strip[y:y + seg_h] = seg
            y += seg_h - seam
        else:
            ramp = np.linspace(0, 1, seam)[:, None, None]
            ramp = 0.5 - 0.5 * np.cos(ramp * np.pi)
            prev = strip[y:y + seam]
            cur = seg[:seam]
            strip[y:y + seam] = prev * (1 - ramp) + cur * ramp
            strip[y + seam:y + seg_h] = seg[seam:]
            y += seg_h - seam

    # crop/pad to exactly poster_h
    if total_h >= poster_h:
        top = (total_h - poster_h) // 2
        strip = strip[top:top + poster_h]
    else:
        pad = poster_h - total_h
        strip = np.pad(strip, ((0, pad), (0, 0), (0, 0)), mode="edge")
    return strip


def add_star_speckle(shape, seed=3, density=0.09, radius=0.7):
    """Dense per-pixel speckle, generated with wrap-around blur so it's
    exactly seamless with no FFT step needed. This is deliberately the
    DOMINANT texture layer: a sparse landmark (a few dozen bright points per
    tile) is instantly recognizable once repeated 40+ times, but a dense
    per-pixel speckle field has no individual feature the eye can lock onto,
    which is what actually hides the repeat in real Magic Eye backgrounds."""
    h, w = shape
    rng = np.random.default_rng(seed)
    n = int(h * w * density)
    ys, xs = rng.integers(0, h, n), rng.integers(0, w, n)
    canvas = np.zeros((h, w), dtype=np.float32)
    canvas[ys, xs] = rng.uniform(80, 255, n)
    ksize = max(3, int(radius * 4) | 1)
    pad = ksize
    padded = np.pad(canvas, pad, mode="wrap")
    blurred = cv2.GaussianBlur(padded, (ksize, ksize), radius)
    canvas = blurred[pad:pad + h, pad:pad + w]
    canvas -= canvas.mean()
    return canvas


# Two gradients, both in the pink/blue/purple family but skewed cool vs.
# warm. A single fixed gradient (the previous iteration) produces the same
# hue-vs-brightness relationship everywhere, which is part of why the whole
# poster read as visually uniform despite the wash's brightness gradient --
# every bright spot is exactly the same pink, every dark spot exactly the
# same navy. Blending between these two per-region (see `hue_field` below)
# means brightness and hue vary somewhat independently across the poster,
# closer to how the reference has genuinely different-looking patches, not
# just a brightness gradient over one fixed palette.
COOL_STOPS = [
    (0.00, (8, 10, 34)),
    (0.22, (22, 24, 92)),
    (0.42, (55, 35, 150)),
    (0.62, (110, 60, 175)),
    (0.80, (170, 110, 210)),
    (1.00, (230, 220, 250)),
]
WARM_STOPS = [
    (0.00, (12, 8, 28)),
    (0.22, (45, 15, 75)),
    (0.42, (120, 30, 115)),
    (0.62, (195, 50, 140)),
    (0.80, (240, 105, 160)),
    (1.00, (255, 225, 215)),
]


def _duotone_lut(norm, stops):
    positions = np.array([s[0] for s in stops])
    colors = np.array([s[1] for s in stops], dtype=np.float32)
    out = np.empty(norm.shape + (3,), dtype=np.float32)
    flat_norm = norm.ravel()
    for c in range(3):
        out[..., c] = np.interp(flat_norm, positions, colors[:, c]).reshape(norm.shape)
    return out


def duotone_recolor(arr, hue_field, hue_keep=0.45, contrast=1.0, gamma=1.0):
    """Recolor by VALUE through a pink/blue/purple gradient instead of just
    boosting the saturation of whatever hues the source photos happened to
    have (photo-literal saturation boost gave saturated primary colors, not
    the reference's jewel tones -- see PLAN.md iteration 4).

    `hue_field` is a slow, non-periodic [0,1] map (see smooth_noise_field)
    blending between a cooler and a warmer version of the gradient, so
    different regions of the poster skew more blue or more pink
    independently of brightness -- see the comment above COOL_STOPS/
    WARM_STOPS for why this matters.

    Uses in-place ops and drops intermediates promptly -- see the OOM note
    in PLAN.md; this runs at full poster resolution (7200x5400x3)."""
    arr = np.clip(arr, 0, 255).astype(np.float32)
    gray = arr.mean(axis=2)
    lo, hi = np.percentile(gray, [1, 99])
    norm = np.clip((gray - lo) / max(hi - lo, 1e-6), 0, 1)
    del gray

    cool = _duotone_lut(norm, COOL_STOPS)
    warm = _duotone_lut(norm, WARM_STOPS)
    del norm
    hf = hue_field[..., None]
    duotone = cool * (1 - hf) + warm * hf
    del cool, warm

    # blend in a little of the original hue for variety, majority duotone
    np.multiply(arr, hue_keep, out=arr)
    np.multiply(duotone, 1 - hue_keep, out=duotone)
    np.add(arr, duotone, out=arr)
    del duotone

    # contrast + gamma for punch (bright speckle pops, ground stays deep)
    np.subtract(arr, 128, out=arr)
    np.multiply(arr, contrast, out=arr)
    np.add(arr, 128, out=arr)
    np.clip(arr, 0, 255, out=arr)
    np.multiply(arr, 1.0 / 255.0, out=arr)
    np.power(arr, gamma, out=arr)
    np.multiply(arr, 255.0, out=arr)
    np.clip(arr, 0, 255, out=arr)
    return arr


def _slice_composite_panels(path, n_panels, trim_frac=0.03, out_prefix="panel"):
    """Split a multi-panel composite image (several separate photos side by
    side with thin white divider borders) into individual single-panel
    files, trimming a margin off each edge to drop the divider itself.

    Used to turn nasa_four_famous_nebulae.jpg (4 separate Hubble photos in
    one file) into 4 extra usable detail_tile sources. With only 2 sources,
    build_detail_strip's round-robin MUST alternate every single segment
    (A/B/A/B/...) -- there's no other option -- and that strict alternation
    itself reads as an obvious repeating pattern down the poster, even once
    the crop-diversity fix (see best_detail_crop) makes the A segments not
    look identical to each other. More same-character sources breaks up
    that strict period-2 rhythm into something far less mechanical."""
    pil = ImageOps.exif_transpose(Image.open(path).convert("RGB"))
    w, h = pil.size
    panel_w = w // n_panels
    trim = int(panel_w * trim_frac)
    paths = []
    for i in range(n_panels):
        x0 = i * panel_w + trim
        x1 = (i + 1) * panel_w - trim
        panel = pil.crop((x0, 0, x1, h))
        out_path = f"{OUT_DIR}/{out_prefix}_{i}.png"
        panel.save(out_path)
        paths.append(out_path)
    return paths


if __name__ == "__main__":
    wash_sources = [
        f"{SRC_DIR}/nasa_pillars_of_creation.jpg",
        f"{SRC_DIR}/nasa_eagle_nebula_wise.jpg",
        f"{SRC_DIR}/nasa_mountains_of_creation.jpg",
        f"{SRC_DIR}/nasa_four_famous_nebulae.jpg",
    ]
    wash = color_wash(wash_sources, POSTER_W, POSTER_H)

    # real-photo band-passed texture carrying genuine mid-scale structure
    # (wisps/filaments/curls). Built as a full-height STRIP that's seamless
    # horizontally only (see build_detail_strip) -- looking directly at real
    # Magic Eye reference images showed they repeat at a small scale
    # left-to-right, but vary freely top-to-bottom (sometimes in visible
    # bands), never as a small tile repeated in a 2D grid. A 2D-repeating
    # tile (the previous architecture) is inherently more uniform/"blocky"
    # since it forces identical content to recur down the poster too.
    # Source switched from the WISE infrared image (inherently soft/low
    # angular resolution) to crisp optical Hubble images with fine detail --
    # this was the main cause of the "low fidelity" look flagged earlier.
    # Multiple sources are blended (see detail_tile) so no single crop's
    # standout feature repeats as an obvious "blocky" motif.
    # NOTE: nasa_eagle_nebula_wise.jpg deliberately excluded here (kept only
    # in wash_sources above). It's a WISE infrared image with a
    # fundamentally different texture character -- softer, larger diffuse
    # blobs -- from the two crisp optical Hubble sources below. Segment
    # normalization (mean/std matching in build_detail_strip) can equalize
    # brightness and color balance between segments, but it can't fix a
    # difference in texture TYPE -- whenever the round-robin source
    # selection landed on this source, that segment looked like a visibly
    # different "fabric" from its neighbors, reading as a hard seam however
    # well the cross-fade and color matching were tuned. Using only sources
    # with matching optical character removes the mismatch at its root.
    # Added the 4 individual panels of nasa_four_famous_nebulae.jpg (sliced
    # apart to drop the white divider borders between them) as 4 more
    # same-character sources -- see _slice_composite_panels docstring for
    # why: with only 2 sources the round-robin has no choice but to
    # alternate every single segment, and that strict period-2 rhythm was
    # part of what read as an "obvious repeating pattern" vertically even
    # after fixing same-source segments from cropping identically.
    panel_paths = _slice_composite_panels(f"{SRC_DIR}/nasa_four_famous_nebulae.jpg", 4)
    detail_sources = [
        f"{SRC_DIR}/nasa_pillars_of_creation.jpg",
        f"{SRC_DIR}/nasa_mountains_of_creation.jpg",
    ] + panel_paths
    detail_strip = build_detail_strip(detail_sources, TILE_PX, POSTER_H)

    # a lighter dusting of fine speckle on top for glitter/sparkle, at lower
    # weight than before so it accents the structure instead of drowning it.
    # Applied across the WHOLE strip (not one small tile) so sparkle also
    # varies top-to-bottom instead of repeating in a small grid. radius
    # scales with RES_SCALE so the preview stays a trustworthy proxy for the
    # full-res print.
    stars = add_star_speckle((POSTER_H, TILE_PX), seed=3, density=0.05, radius=0.7 * RES_SCALE)
    detail_strip = detail_strip + stars[..., None] * np.array([1.0, 0.97, 0.85]) * 0.6
    del stars

    Image.fromarray(np.clip(detail_strip + 128, 0, 255).astype(np.uint8)).save(f"{OUT_DIR}/cover_art_v3_detail_only{'_full' if FULL else ''}.png")

    reps_x = POSTER_W // TILE_PX
    detail_full = np.tile(detail_strip, (1, reps_x, 1))
    del detail_strip

    # Regional texture-density envelope: a slow, non-periodic multiplier
    # over the tiled detail layer so some parts of the poster read busier/
    # brighter and others calmer, instead of literally the same texture
    # energy everywhere. This is on top of the existing color wash gradient
    # (which the user specifically liked) -- it adds a second, independent
    # axis of variation rather than replacing the gradient.
    density_field = smooth_noise_field(POSTER_W, POSTER_H, seed=99, down=7, blur_frac=0.22)
    density_field = 0.65 + density_field * 0.7  # remap to roughly [0.65, 1.35]
    np.multiply(detail_full, density_field[..., None], out=detail_full)
    del density_field

    np.multiply(detail_full, 1.0, out=detail_full)
    np.add(wash, detail_full, out=wash)
    del detail_full
    final = wash
    del wash
    import gc
    gc.collect()

    # Regional hue envelope (see duotone_recolor docstring): independent of
    # the density field above, so color-skew and texture-energy vary on
    # different spatial patterns rather than moving in lockstep.
    hue_field = smooth_noise_field(POSTER_W, POSTER_H, seed=42, down=5, blur_frac=0.20)
    final = duotone_recolor(final, hue_field)
    del hue_field
    final = final.astype(np.uint8)

    suffix = "_full" if FULL else ""
    Image.fromarray(final).save(f"{OUT_DIR}/cover_art_v3{suffix}.png")
    print("saved", final.shape)
