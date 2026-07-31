"""
Flat, non-extruded "MARRY ME?" depth map: each letter is a single-height
raised plateau with a small rounded bevel at its own edge, rather than the
earlier marry_me_depthmap.png's slanted 3D extrusion + drop-shadow style.

The extruded version encodes a LOT of depth variation per letter (the
receding side faces span the full range from background to the front-face
height), which is exactly why it read as confusing/hard-to-read once
encoded into a stereogram -- an autostereogram's legibility comes from
having clean, consistent depth WITHIN a shape and clear discontinuities
AT its boundary, not smooth ramps bleeding across most of the letterform.
A flat plateau (constant height across the whole letter, tapering only in
a thin bevel band right at the edge) gives exactly that: one clear
depth step per letter, easy for the eye to lock onto.

Built directly at the poster's 4:3 aspect (matching 7200x5400 exactly) so
no letterboxing/fitting is needed downstream.

REVISION 2: the flat-plateau fix alone wasn't sufficient -- once encoded
against the SAME 600px pattern tile used for the ship (required for the
two posters to look visually consistent, same "grain"/scale of cover art),
the letter strokes at the original font size (~150px wide at full res)
were still much narrower than the 600px pattern period, so there wasn't
enough independent texture across a stroke's width for stereo fusion.
(A separate experiment building a finer 150px pattern tile *did* fix
legibility, but broke visual consistency with the ship poster, which
defeats the actual goal of two similar-looking covers with different
hidden art -- rejected.)

REVISION 2 fix was to render the text drastically larger/heavier (1650pt,
~340-520px strokes) so stroke width approached the 600px pattern period.
That fixed stereo pop but made the letterforms themselves hard to read as
TEXT -- at that weight adjacent strokes (e.g. an R's bowl and leg) nearly
merge, and the letters read as heavy blobs rather than legible glyphs.

REVISION 3: since then, a fine pink-noise texture overlay was added to the
shared pattern (build_pattern_pink_noise_overlay.py) specifically to give
autostereograms better fine-detail matching per Yankelevsky et al. 2015 --
this does real work independent of raw stroke width (their psychophysical
tests got good letter identification even down to 20-40px letter sizes
using pink noise, on a MUCH smaller stereogram than ours). With that fix
in place, we no longer need brute-force letter thickness to carry all the
legibility burden, so the font size comes back down to a normal bold
weight for readable letterforms, while staying well above the size where
pink noise stops helping.

REVISION 4: 950pt read fine as letterforms but looked too small/unprominent
on the full poster; 1300pt (MARRY filling ~72% of canvas width) was the
right visual size.

REVISION 5: switch to rounded letterforms and drop the bevel ramp entirely
-- solid/uniform depth (255) everywhere inside each letter, 0 outside, no
BASE+bevel gradient at all. No rounded-corner font is installed locally
(checked fc-list for Comfortaa/Quicksand/Varela/Baloo/Nunito/Rubik/
Fredoka -- none present), so corners are rounded geometrically: render the
normal bold glyph mask, then blur + re-threshold it. Blurring a binary
mask and thresholding at 0.5 is a standard way to round both convex AND
concave corners by a radius proportional to the blur sigma, without
needing an actual rounded typeface.

REVISION 6: thinner stroke -- switched from Poppins/DejaVu Bold to Poppins
Medium (same point size), which drops stroke widths from ~230-300px to
~140-155px. ROUND_SIGMA scaled down to match (a rounding radius close to
half the new, thinner stroke width would start eroding strokes away
instead of just rounding their corners).

REVISION 7: user reported visual "distortion" / continued hard-to-read
text. Root cause has two parts. (1) Inherent: rounded/diagonal letterforms
(M, A, R, Y all have diagonal or curved strokes) don't hold a steady
vertical edge the way a blocky font would, so in phase-accumulation SIRDS
the compression zone's boundary drifts sideways row-to-row, reading as a
flowing wave rather than a crisp cutout -- not something we can eliminate
without reverting to blockier letters. (2) Fixable: REVISION 5 set the
letter plateau to the absolute max depth (1.0), a full jump from
background separation to minimum separation at the letter edge.
Autostereogram design guidance explicitly warns against depth content
sitting at the extreme ends of the encodable range -- a maximal jump makes
the edge discontinuity as sharp as possible, worsening edge
echo/miss-correspondence artifacts, which compounds badly with an edge
that's also wandering diagonally. Fix: cap the plateau at a moderate depth
value instead of 1.0, still perfectly flat/uniform inside (no gradient),
just not touching the extreme end of the range.
"""
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont

OUT_DIR = "/sessions/compassionate-charming-albattani/mnt/outputs"

W, H = 7200, 5400   # full print resolution, rendered directly
FONT_SIZE = 1300      # same point size as the bold version; Medium weight's
                      # narrower advance widths mean MARRY now fills ~64%
                      # of canvas width rather than ~72%
ROUND_SIGMA = 24.0    # scaled down from 34 to suit the thinner ~140-155px
                      # strokes (half-stroke ~70-75px, still comfortably
                      # bigger than sigma so strokes round without eroding)
AA_SIGMA = 1.5        # small blur for edge anti-aliasing only, after
                      # rounding+re-thresholding back to a hard mask
PLATEAU_DEPTH = 0.62  # moderate depth instead of the full 1.0 -- still
                      # flat/uniform inside the letter, just not sitting at
                      # the extreme end of the encodable depth range


def make_flat_text_depthmap(lines, w, h):
    depth_img = Image.new("L", (w, h), 0)
    d = ImageDraw.Draw(depth_img)
    font = None
    for path in [
        "/usr/share/fonts/truetype/google-fonts/Poppins-Medium.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]:
        try:
            font = ImageFont.truetype(path, FONT_SIZE)
            break
        except Exception:
            continue
    if font is None:
        font = ImageFont.load_default()

    line_bboxes = [d.textbbox((0, 0), line, font=font) for line in lines]
    line_h = max(b[3] - b[1] for b in line_bboxes)
    gap = int(line_h * 0.4)
    total_h = line_h * len(lines) + gap * (len(lines) - 1)
    y = (h - total_h) / 2
    for line, bbox in zip(lines, line_bboxes):
        tw = bbox[2] - bbox[0]
        x = (w - tw) / 2 - bbox[0]
        d.text((x, y - bbox[1]), line, fill=255, font=font)
        y += line_h + gap

    mask = np.asarray(depth_img, dtype=np.float32) / 255.0

    # round the corners: blur the sharp binary mask, then re-threshold at
    # 0.5 -- rounds both outer (convex) and inner (concave) corners by a
    # radius proportional to ROUND_SIGMA, since a corner needs less area
    # above 0.5 to survive than a flat edge does
    rounded_soft = cv2.GaussianBlur(mask, (0, 0), ROUND_SIGMA)
    rounded_mask = (rounded_soft > 0.5).astype(np.float32)

    # solid/uniform depth: PLATEAU_DEPTH everywhere inside the rounded
    # mask, 0 outside -- still no bevel ramp/gradient at all inside the
    # letter (per "no variation in depth"), but PLATEAU_DEPTH is now a
    # moderate value rather than the full 1.0. Autostereogram design
    # guidance explicitly warns against depth content sitting at the very
    # ends of the encodable range (0 or 1.0) -- a full-range jump makes the
    # edge discontinuity as extreme as possible, worsening edge artifacts
    # (echoes/miss-correspondence), which compounds with these letters'
    # diagonal/curved edges (see module docstring REVISION 7) to look like
    # a wavy "distortion" rather than a clean pop. Only a small blur is
    # applied afterward purely for edge anti-aliasing.
    relief = cv2.GaussianBlur(rounded_mask * PLATEAU_DEPTH, (0, 0), AA_SIGMA)
    return relief


if __name__ == "__main__":
    relief_full = make_flat_text_depthmap(["MARRY", "ME?"], W, H)
    relief_full = np.clip(relief_full, 0, 1)

    out = (relief_full * 255).astype(np.uint8)
    Image.fromarray(out).save(f"{OUT_DIR}/depthmap_marryme_flat_full.png")
    Image.fromarray(out).resize((900, 675), Image.LANCZOS).save(
        f"{OUT_DIR}/depthmap_marryme_flat_preview.png")
    print("saved", out.shape, "max", out.max(), "interior nonzero std",
          out[out > 0].std())

    mask = out > 10
    rows = np.where(mask.any(axis=1))[0]
    cols = np.where(mask.any(axis=0))[0]
    print("text bbox rows", rows.min(), rows.max(), "height", rows.max() - rows.min())
    print("text bbox cols", cols.min(), cols.max(), "width", cols.max() - cols.min())
    row = mask[rows.min() + 200, :]
    edges = np.diff(row.astype(int))
    starts = np.where(edges == 1)[0]
    ends = np.where(edges == -1)[0]
    print("segment widths at sample row:", (ends[:len(starts)] - starts[:len(starts)]))
