#!/usr/bin/env python3
"""
build_font.py — build VoynichCurrier.ttf from Letters/Currier/{1..38}.gif

Every glyph's ink is resampled to a common height (TARGET_H px, aspect kept;
--box also forces a common width), placed on a common baseline, and converted
to pixel-exact TrueType outlines: one rectangle contour per horizontal ink run.
Enclosed counters (holes in o-like glyphs) render correctly because hole pixels
carry no contour — non-zero winding leaves them empty.

Run with --smooth to build VoynichCurrierSmooth.ttf with traced TrueType curves.
Run with --mirror to build VoynichCurrierMirrored.ttf with horizontally
reflected smooth outlines. Both modes require the Potrace shared library.

cmap: the Currier alphabet (A-Z, 0-9 per Table 1 of voynich.nu) for the 36
glyphs that have a single-character Currier code, plus Private Use Area
U+E000..U+E025 in file order 1..38, plus space.
"""

import csv
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
from fontTools.fontBuilder import FontBuilder
from fontTools.pens.ttGlyphPen import TTGlyphPen

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "Letters" / "Currier"
OUT = ROOT / "VoynichCurrier.ttf"
CMAP_OUT = SRC / "font_cmap.csv"
SPECIMEN = ROOT / "Letters" / "specimen.png"

K = 40           # font units per source pixel
TARGET_H = 22    # common ink height in px (= tallest source glyph -> never shrinks)
THRESH = 128     # ink = grey value < THRESH

# glyph number -> Currier-alphabet character (Table 1, voynich.nu); None = no
# single-character code (v and x are written "(v)"/"(n)" -> PUA only)
CURRIER_CHAR = {
    1: "A", 2: "Y", 3: "S", 4: "X", 5: "W", 6: "Q", 7: "8", 8: "C", 9: "V",
    10: "6", 11: "I", 12: "1", 13: "5", 14: "3", 15: "0", 16: "H", 17: "L",
    18: "M", 19: "U", 20: "G", 21: "K", 22: "N", 23: "T", 24: "7", 25: "F",
    26: "E", 27: "J", 28: "D", 29: "O", 30: "B", 31: "4", 32: "R", 33: "2",
    34: "Z", 35: "P", 36: None, 37: None, 38: "9",
}


def load_mask(path: Path):
    im = Image.open(path).convert("L")
    w, h = im.size
    px = im.load()
    return {(x, y) for y in range(h) for x in range(w) if px[x, y] < THRESH}


def normalize(mask, target_h, target_w=None):
    """Nearest-neighbour resample of the ink bbox to target_h (x target_w)."""
    xs = [x for x, _ in mask]
    ys = [y for _, y in mask]
    x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
    src_w, src_h = x1 - x0 + 1, y1 - y0 + 1
    sy = target_h / src_h
    sx = (target_w / src_w) if target_w else sy
    out_w = target_w if target_w else round(src_w * sx)
    out = set()
    for j in range(target_h):
        sj = min(max(y0 + int((j + 0.5) / sy), y0), y1)
        for i in range(out_w):
            si = min(max(x0 + int((i + 0.5) / sx), x0), x1)
            if (si, sj) in mask:
                out.add((i, j))
    return out, out_w


def rectangles(mask):
    """One rectangle contour per horizontal ink run, in font units (y up)."""
    contours = []
    for j in range(TARGET_H):
        row = sorted(x for x, y in mask if y == j)
        if not row:
            continue
        # group into runs
        runs, start, prev = [], row[0], row[0]
        for x in row[1:]:
            if x == prev + 1:
                prev = x
                continue
            runs.append((start, prev))
            start = prev = x
        runs.append((start, prev))
        y0f = (TARGET_H - 1 - j) * K          # font-space y of run bottom
        y1f = (TARGET_H - j) * K              # run top
        for a, b in runs:
            xa, xb = a * K + K, (b + 1) * K + K   # 1 px left bearing
            contours.append([(xa, y0f), (xa, y1f), (xb, y1f), (xb, y0f)])
    return contours


def write_specimen(rows, font_path, specimen_path, family, comparison_path=None, *,
                   subtitle="Currier keys and Unicode code points in GIF order"):
    """Render the installed-font characters and their labels from the cmap."""
    fonts = [ImageFont.truetype(str(font_path), size=50)]
    if comparison_path:
        fonts.insert(0, ImageFont.truetype(str(comparison_path), size=50))
    title = ImageFont.load_default(size=30)
    label = ImageFont.load_default(size=15)
    characters = [ch or chr(int(pua[2:], 16)) for _, _, ch, pua in rows]
    columns = 4 if comparison_path else 8
    glyph_width = max(round(font.getlength(ch)) for font in fonts for ch in characters)
    cell_width = max(124, (glyph_width + 16) * len(fonts) + 8)
    cell_height = 110
    margin, top = 28, 104
    row_count = (len(rows) + columns - 1) // columns
    im = Image.new("RGB", (columns * cell_width + 2 * margin,
                            top + row_count * cell_height + margin), "#faf7f0")
    draw = ImageDraw.Draw(im)
    ink, muted = "#28231e", "#62584c"
    draw.text((margin, 23), family, font=title, fill=ink)
    if comparison_path:
        subtitle = "Original on the left · Smooth on the right"
    draw.text((margin, 66), subtitle, font=label, fill=muted)
    for i, ((_, _, key, pua), character) in enumerate(zip(rows, characters)):
        row, column = divmod(i, columns)
        left, y = margin + column * cell_width, top + row * cell_height
        center = left + cell_width // 2
        draw.line((left + 6, y, left + cell_width - 6, y), fill="#ded6c9")
        for index, font in enumerate(fonts):
            x = left + (2 * index + 1) * cell_width // (2 * len(fonts))
            draw.text((x, y + 60), character, font=font, fill=ink, anchor="ms")
        draw.text((center, y + 86), "  /  ".join(filter(None, (key, pua))),
                  font=label, fill=muted, anchor="mm")
    im.save(specimen_path)


def main():
    box = "--box" in sys.argv[1:]
    target_w = TARGET_H if box else None
    mirror = "--mirror" in sys.argv[1:]
    smooth = mirror or "--smooth" in sys.argv[1:]
    variant = "Mirrored" if mirror else "Smooth" if smooth else ""
    font_path = OUT.with_stem(OUT.stem + variant)
    specimen_path = SPECIMEN.with_stem(f"{SPECIMEN.stem}-{variant.lower()}") if variant else SPECIMEN
    family = f"Voynich Currier {variant}".rstrip()
    ps_name = family.replace(" ", "") + "-Regular"
    if smooth:
        from trace_currier import load_potrace, smooth_glyph

        potrace = load_potrace()

    files = [SRC / f"{n}.gif" for n in CURRIER_CHAR]
    missing = [p.name for p in files if not p.is_file()]
    if missing:
        print(f"ERROR: missing glyph GIFs: {', '.join(missing)}", file=sys.stderr)
        return 1

    glyph_order = [".notdef", "space"] + [f"currier{n:02d}" for n in range(1, 39)]
    cmap = {32: "space"}
    glyf = {".notdef": TTGlyphPen(None).glyph(), "space": TTGlyphPen(None).glyph()}
    metrics = {".notdef": (0, 0), "space": (8 * K, 0)}
    cmap_rows = []

    # number -> original pre-rename name (a.gif, cfh.gif, ...) from mapping.csv
    original_names = {}
    map_path = SRC / "mapping.csv"
    if map_path.exists():
        with map_path.open(newline="") as f:
            for row in csv.DictReader(f):
                original_names[int(row["number"])] = row["original_name"]

    print("num  orig_name   ink_w  ink_h  currier  pua")
    for n, p in enumerate(files, start=1):
        gname = f"currier{n:02d}"
        if smooth:
            glyf[gname], metrics[gname] = smooth_glyph(
                potrace, p, THRESH, TARGET_H * K, target_w * K if box else None, K, mirror=mirror)
            ink_w = round((metrics[gname][0] - 2 * K) / K)
        else:
            mask = load_mask(p)
            if not mask:
                print(f"ERROR: {p.name} is empty", file=sys.stderr)
                return 1
            mask, out_w = normalize(mask, TARGET_H, target_w)
            pen = TTGlyphPen(None)
            for c in rectangles(mask):
                pen.moveTo(c[0])
                for pt in c[1:]:
                    pen.lineTo(pt)
                pen.closePath()
            glyf[gname] = pen.glyph()
            ink_w = max(x for x, _ in mask) - min(x for x, _ in mask) + 1
            metrics[gname] = ((out_w + 2) * K, K)

        ch = CURRIER_CHAR[n]
        pua = 0xE000 + n - 1
        if ch:
            cmap[ord(ch)] = gname
        cmap[pua] = gname
        orig = original_names.get(n, p.name)
        cmap_rows.append([n, orig, ch or "", f"U+{pua:04X}"])
        print(f"{n:>3}  {orig:>6}  {ink_w:>4}  {TARGET_H:>4}  {ch or '-':>6}  U+{pua:04X}")

    with CMAP_OUT.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["number", "original_name", "currier_char", "pua"])
        w.writerows(cmap_rows)

    fb = FontBuilder(1000, isTTF=True)
    fb.setupGlyphOrder(glyph_order)
    fb.setupCharacterMap(cmap)
    fb.setupGlyf(glyf)
    fb.setupHorizontalMetrics(metrics)
    fb.setupHorizontalHeader(ascent=880, descent=-200, lineGap=0)
    fb.setupNameTable({
        "familyName": family,
        "styleName": "Regular",
        "uniqueFontIdentifier": f"{ps_name};2026-12-07",
        "fullName": f"{family} Regular",
        "psName": ps_name,
        "trademark": "",
        "description": "Voynich glyphs 1-38 (Currier folder), normalised to equal height.",
        "sampleText": "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789",
    })
    fb.setupOS2(sTypoAscender=880, sTypoDescender=-200, sTypoLineGap=0,
                usWinAscent=900, usWinDescent=200, sxHeight=880, sCapHeight=880,
                usWeightClass=400, widthClass=5, fsType=0)
    fb.setupPost()
    fb.save(str(font_path))
    comparison_path = OUT if smooth and not mirror and OUT.is_file() else None
    write_specimen(cmap_rows, font_path, specimen_path, family, comparison_path)
    print(f"\nwrote {font_path} ({font_path.stat().st_size} bytes)")
    print(f"wrote {specimen_path}")
    print(f"cmap entries: {len(cmap)}  glyphs: {len(glyph_order)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
