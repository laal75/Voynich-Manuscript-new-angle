"""Use registered VoynichDuctus scans in the viewer's PDF coordinate frame."""

import json
import math
from functools import lru_cache
from pathlib import PurePosixPath
from zipfile import BadZipFile, ZipFile

from PIL import Image

from glyph_review import read_json
from transcribe_qwen4 import ROOT


MANIFEST = ROOT / "assistated" / "ductus-scan-registration.json"
ARCHIVES = MANIFEST.parent / "VoynichDuctus" / "releases" / "dataset_zips"


@lru_cache(maxsize=1)
def registrations():
    return read_json(MANIFEST).get("pages", {})


def matching_scans(number, pdf_size):
    return [entry for entry in registrations().get(str(number), [])
            if tuple(entry["pdf_size"]) == pdf_size]


def display_scan(number, pdf_page):
    """Return a higher-resolution image of the same view, with PDF edge fill."""
    try:
        scans = []
        for entry in matching_scans(number, pdf_page.size):
            xx, xy, x0, yx, yy, y0 = entry["inverse"]
            density = min(math.hypot(xx, yx), math.hypot(xy, yy))
            if density > 1:
                scans.append((density, entry))
        if not scans:
            return pdf_page
        # Bound the display cache for oversized foldouts and keep the same frame
        # for every panel so the original PDF coordinates still describe all edits.
        density = min(min(scale for scale, _ in scans),
                      math.sqrt(16_000_000 / (pdf_page.width * pdf_page.height)))
        size = tuple(round(length * density) for length in pdf_page.size)
        sx, sy = pdf_page.width / size[0], pdf_page.height / size[1]
        result = pdf_page
        for _, entry in sorted(scans, key=lambda scan: scan[0]):
            try:
                with ZipFile(ARCHIVES / entry["archive"]) as archive, archive.open(entry["image"]) as stream:
                    with Image.open(stream) as image:
                        if image.size != tuple(entry["source_size"]):
                            continue
                        source = image.convert("RGBA")
            except (OSError, BadZipFile, KeyError, ValueError):
                continue
            xx, xy, x0, yx, yy, y0 = entry["inverse"]
            aligned = source.transform(
                size, Image.Transform.AFFINE, (xx * sx, xy * sy, x0, yx * sx, yy * sy, y0),
                resample=Image.Resampling.BICUBIC,
            )
            alpha = aligned.getchannel("A")
            if alpha.getextrema()[0] == 255:
                result = aligned.convert("RGB")
            else:
                if result is pdf_page:
                    result = pdf_page.resize(size, Image.Resampling.BICUBIC)
                result.paste(aligned, mask=alpha)
        return result
    except (OSError, BadZipFile, KeyError, TypeError, ValueError):
        return pdf_page


@lru_cache(maxsize=1)
def coordinate_archives():
    members = {}
    for path in sorted(ARCHIVES.glob("voynich_coords_part*.zip")):
        try:
            with ZipFile(path) as archive:
                members.update((name, path) for name in archive.namelist()
                               if name.startswith("voynich/pages/") and name.endswith(".json"))
        except (OSError, BadZipFile):
            continue
    return members


def ductus_word_boxes(number, pdf_size):
    """Map source word rectangles to the editable PDF coordinate frame."""
    try:
        scans = matching_scans(number, pdf_size)
    except (OSError, BadZipFile, KeyError, TypeError, ValueError):
        return []
    return [box for entry in scans for box in panel_boxes(entry, pdf_size)]


def panel_boxes(entry, pdf_size):
    member = str(PurePosixPath(entry["image"]).with_suffix(".json"))
    path = coordinate_archives().get(member)
    if path is None:
        return []
    try:
        with ZipFile(path) as archive, archive.open(member) as stream:
            words = json.load(stream)["words"]
    except (OSError, BadZipFile, KeyError, TypeError, ValueError):
        return []
    xx, xy, x0, yx, yy, y0 = entry["inverse"]
    determinant = xx * yy - xy * yx
    if determinant <= 0:
        return []
    width, height = pdf_size
    boxes = []
    for word in words:
        top, left, bottom, right = word["bbox"]
        points = [((yy * (x - x0) - xy * (y - y0)) / determinant,
                   (xx * (y - y0) - yx * (x - x0)) / determinant)
                  for x, y in ((left, top), (right, top), (left, bottom), (right, bottom))]
        xs, ys = zip(*points)
        box = [max(0, math.floor(min(xs))), max(0, math.floor(min(ys))),
               min(width, math.ceil(max(xs))), min(height, math.ceil(max(ys)))]
        if box[2] > box[0] and box[3] > box[1]:
            boxes.append(box)
    return boxes
