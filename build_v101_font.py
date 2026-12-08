#!/usr/bin/env python3
"""Trace the glyph cells of all four keyboard groups in v101a.jpg."""

import csv
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
from fontTools.agl import UV2AGL
from fontTools.fontBuilder import FontBuilder
from fontTools.pens.boundsPen import BoundsPen
from fontTools.pens.ttGlyphPen import TTGlyphPen

from trace_currier import TRACE_SCALE, glyph_from_outline, load_potrace, trace_image


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "Letters" / "v101" / "v101a.jpg"
EXTRACTED = SOURCE.parent / "third-box"
FONT = ROOT / "VoynichV101ThirdBox.ttf"
FAMILY = "Voynich v101 Third Box"
PS_NAME = "VoynichV101ThirdBox-Regular"

# Grid line positions and key labels in the original 480 × 572 scan.
# Spaces mark cells with no glyph, including the boxes beside O and @.
ROW_EDGES = (36, 63, 91, 118, 145, 173, 200, 228, 255, 282,
             310, 337, 365, 392, 419, 447, 474, 502, 529, 556)
GROUPS = (
    (101, 134, "abcdefghijklmnopqr "),
    (204, 235, "ABCDEFGHIJKLMN PQR "),
    (307, 332, "stuvwxyz123456789\\ "),
    (408, 436, "STUVWXYZ! #$%^&*(|+"),
)
THRESHOLD = 184
UNITS_PER_PIXEL = 50
BASELINE_IN_CROP = 17
BEARING = 50


def write_specimen(keys_by_cell):
    font = ImageFont.truetype(str(FONT), size=44)
    title = ImageFont.load_default(size=30)
    label = ImageFont.load_default(size=15)
    margin, top, cell_width, cell_height = 28, 121, 171, 62
    image = Image.new("RGB", (2 * margin + 4 * cell_width, top + 19 * cell_height + margin),
                      "#faf7f0")
    draw = ImageDraw.Draw(image)
    ink, muted = "#28231e", "#62584c"
    draw.text((margin, 23), FAMILY, font=title, fill=ink)
    draw.text((margin, 66), "Glyphs from the four keyboard groups in v101a.jpg",
              font=label, fill=muted)
    for group in range(1, 5):
        x = margin + (group - 1) * cell_width
        draw.text((x + 12, 96), f"Group {group}", font=label, fill=muted)
        for row in range(1, len(ROW_EDGES)):
            y = top + (row - 1) * cell_height
            draw.line((x + 8, y, x + cell_width - 8, y), fill="#ded6c9")
            key = keys_by_cell.get((group, row))
            if key:
                draw.text((x + 20, y + 34), key, anchor="mm", font=label, fill=muted)
                draw.text((x + 100, y + 43), key, anchor="ms", font=font, fill=ink)
    image.save(EXTRACTED / "specimen.png")


def main():
    with Image.open(SOURCE) as image:
        if image.size != (480, 572):
            raise ValueError(f"{SOURCE.name} has an unexpected size: {image.size}")
        chart = image.convert("L")

    potrace = load_potrace()
    cmap = {32: "space"}
    glyphs = {name: TTGlyphPen(None).glyph() for name in (".notdef", "space")}
    metrics = {".notdef": (0, 0), "space": (240, 0)}
    scale = UNITS_PER_PIXEL / TRACE_SCALE
    samples = []
    for group, (left, right, keys) in enumerate(GROUPS, 1):
        # Preserve the first build's crop coordinates and give the other groups
        # another pixel of padding for strokes close to a grid line.
        inset = 3 if group == 1 else 2
        baseline = (BASELINE_IN_CROP + 3 - inset) * UNITS_PER_PIXEL
        rows = zip(keys, ROW_EDGES[:-1], ROW_EDGES[1:], strict=True)
        for row, (key, top, bottom) in enumerate(rows, 1):
            rectangle = (left, top + inset, right, bottom - inset + 1)
            cell = chart.crop(rectangle)
            blank = cell.getextrema()[0] >= THRESHOLD
            if blank != (key == " "):
                raise ValueError(f"Unexpected cell contents at group {group}, row {row}")
            if blank:
                continue
            code = ord(key)
            name = UV2AGL[code]
            outline = trace_image(potrace, cell, THRESHOLD)
            bounds = BoundsPen(None)
            outline.replay(bounds)
            ink_left, _, ink_right, _ = bounds.bounds
            transform = (scale, 0, 0, -scale, BEARING - ink_left * scale, baseline)
            advance = round((ink_right - ink_left) * scale) + 2 * BEARING
            cmap[code] = name
            glyphs[name], metrics[name] = glyph_from_outline(outline, transform, advance)
            samples.append((group, row, key, rectangle, cell))

    fb = FontBuilder(1000, isTTF=True)
    fb.setupGlyphOrder(list(glyphs))
    fb.font["head"].fontRevision = 1.1
    fb.setupCharacterMap(cmap)
    fb.setupGlyf(glyphs)
    fb.setupHorizontalMetrics(metrics)
    fb.setupHorizontalHeader(ascent=900, descent=-320)
    fb.setupNameTable({
        "familyName": FAMILY,
        "styleName": "Regular",
        "fullName": f"{FAMILY} Regular",
        "psName": PS_NAME,
        "uniqueFontIdentifier": PS_NAME,
        "version": "Version 1.1",
        "description": "Traced from each glyph column of Glen Claston's v101a.jpg keyboard chart.",
    })
    fb.setupOS2(sTypoAscender=900, sTypoDescender=-320,
                usWinAscent=900, usWinDescent=320, sxHeight=300)
    fb.setupPost()
    fb.save(str(FONT))

    EXTRACTED.mkdir(exist_ok=True)
    with (EXTRACTED / "font_cmap.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["row", "key", "codepoint", "source", "column", "left", "top",
                         "right", "bottom", "image", "group"])
        for group, row, key, rectangle, cell in samples:
            codepoint = f"U+{ord(key):04X}"
            filename = f"{key if group == 1 else codepoint}.png"
            cell.save(EXTRACTED / filename)
            writer.writerow([row, key, codepoint, SOURCE.name, group * 3, *rectangle,
                             filename, group])

    write_specimen({(group, row): key for group, row, key, _, _ in samples})
    print(f"Wrote {FONT.name} and {len(samples)} PNG crops in {EXTRACTED}")


if __name__ == "__main__":
    main()
