#!/usr/bin/env python3
"""Box likely manuscript words and send one crop per request to local Qwen4."""

import argparse
import fcntl
import hashlib
import json
import re
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageOps

from glyph_review import read_json, reserve_glyph_ids
from transcribe_qwen4 import (
    PDF, ROOT, ask_model, atomic_write, font_references, pixel_box, reference_chart, render_page,
)


FONT = ROOT / "VoynichV101ThirdBox.ttf"
DEFAULT_OUTPUT = ROOT / "qwen4_transcription" / FONT.stem
PAGE_REGIONS = {
    4: [(203, 469, 449, 575), (580, 485, 942, 590),
        (201, 591, 536, 744), (563, 610, 929, 747)],
}
WORD_PROMPT = """The first image contains one cropped handwritten Voynich word
or short group of marks. The second image is a V101 glyph reference chart.
Read this crop from its right edge to its left edge. Classify each visible
glyph shape using the V-number beneath its closest reference. Write the same
V-number whenever a shape repeats. Include ascenders attached to this word
and ignore stray ink from adjacent lines. Write ? for each unclear glyph. Do not
guess a word or expand the text. Return just a space-separated list of
V-numbers and ? marks, for example 'V18 ? V5'. Return BLANK only if no
handwriting is visible in the crop."""


def ink_image(region, radius):
    gray = ImageOps.grayscale(region)
    background = gray.filter(ImageFilter.GaussianBlur(radius=radius))
    return ImageChops.subtract(background, gray)


def separated_spans(indices, gap):
    if not len(indices):
        return []
    pieces = np.split(indices, np.flatnonzero(np.diff(indices) > gap + 1) + 1)
    return [(int(piece[0]), int(piece[-1]) + 1) for piece in pieces]


def straighten(ink, mask, scale):
    height, width = mask.shape
    y, x = np.where(mask)
    center = (width - 1) / 2
    if len(x) < 20:
        return ink, 0
    smooth = np.ones(max(3, round(5 * scale)))
    best = (-1, 0)
    for slope in np.linspace(-0.15, 0.15, 25):
        rows = np.rint(y - slope * (x - center)).astype(int)
        rows = rows[(rows >= 0) & (rows < height)]
        density = np.convolve(np.bincount(rows, minlength=height), smooth, mode="same")
        # A deskewed word concentrates its strokes on fewer rows.
        score = float(density @ density) - abs(slope) * len(x) ** 2 / height
        if score > best[0]:
            best = (score, slope)
    slope = float(best[1])
    rectified = ink.transform((width, height), Image.Transform.AFFINE,
                              (1, 0, 0, slope, 1, -slope * center),
                              resample=Image.Resampling.BILINEAR)
    return rectified, slope


def box_region(page, bounds):
    x0, y0, x1, y1 = pixel_box(bounds, page)
    region = page.crop((x0, y0, x1, y1))
    width, height = region.size
    scale = page.height / 1536
    ink = ink_image(region, 9 * scale)
    values = np.asarray(ink)
    threshold = max(7, min(18, int(np.quantile(values, 0.91))))
    ink, slope = straighten(ink, values >= threshold, scale)
    mask = np.asarray(ink) >= threshold
    density = np.convolve(mask.sum(axis=1), np.ones(max(3, round(5 * scale))), mode="same")
    row_gap = max(10, round(19 * scale))
    floor = max(10 * scale, np.percentile(density, 35) * 2.0, density.max() * 0.18)
    peaks = []
    for y in np.argsort(density)[::-1]:
        if density[y] < floor:
            break
        if all(abs(y - previous) >= row_gap for previous in peaks):
            peaks.append(int(y))
    peaks.sort()
    result = []
    center = (width - 1) / 2
    core = max(4, round(6 * scale))
    pad = max(2, round(3 * scale))
    for i, y in enumerate(peaks):
        upper = max(0, y - round(24 * scale))
        lower = min(height, y + round(9 * scale))
        if i:
            upper = max(upper, (peaks[i - 1] + y) // 2 - round(9 * scale))
        if i + 1 < len(peaks):
            lower = min(lower, (peaks[i + 1] + y) // 2)
        band = mask[max(upper, y - core):min(lower, y + core + 1)]
        columns = np.flatnonzero(band.sum(axis=0) >= max(1, round(2 * scale)))
        spans = separated_spans(columns, max(3, round(9 * scale)))
        words = []
        for left, right in reversed(spans):
            if right - left < max(7, round(10 * scale)) or band[:, left:right].sum() < 12 * scale:
                continue
            left, right = max(0, left - pad), min(width, right + pad)
            box = [x0 + left,
                   max(y0, int(y0 + upper + min(slope * (left - center), slope * (right - center)))),
                   x0 + right,
                   min(y1, round(y0 + lower + max(slope * (left - center), slope * (right - center))))]
            words.append(box)
        if words:
            result.append({"y": y0 + y, "boxes": words})
    return result


def tall_stroke_top(page, box, top_limit, scale):
    left, top, right, bottom = box
    if top_limit >= top:
        return top
    ink = ink_image(page.crop((left, top_limit, right, bottom)), 9 * scale)
    values = np.asarray(ink)
    threshold = max(7, min(15, int(np.quantile(values, 0.90))))
    strong = values >= threshold
    # Bridge minor interruptions in faint strokes, but base the extent on actual ink.
    connected = np.asarray(Image.fromarray(strong.astype(np.uint8)).filter(ImageFilter.MaxFilter(3))) > 0
    height, width = connected.shape
    seed_top = max(0, height - max(6, round(16 * scale)))
    rows, columns = np.where(strong[seed_top:])
    pending = list(zip((rows + seed_top).tolist(), columns.tolist()))
    seen = np.zeros_like(connected)
    first_ink = top - top_limit
    while pending:
        y, x = pending.pop()
        if seen[y, x]:
            continue
        seen[y, x] = True
        if strong[y, x]:
            first_ink = min(first_ink, y)
        for ny in range(max(0, y - 1), min(height, y + 2)):
            for nx in range(max(0, x - 1), min(width, x + 2)):
                if connected[ny, nx] and not seen[ny, nx]:
                    pending.append((ny, nx))
    if first_ink < top - top_limit:
        return max(top_limit, top_limit + first_ink - max(2, round(3 * scale)))
    return top


def include_tall_strokes(page, lines):
    scale = page.height / 1536
    search = max(24, round(62 * scale))
    limit_above = max(7, round(15 * scale))
    result = []
    for row, line in enumerate(lines):
        boxes = []
        for box in line["boxes"]:
            left, _, right, bottom = box
            # Only a preceding line in the same horizontal area can limit this word.
            previous = next((
                prior for prior in lines[row + 1:]
                if any(min(right, b[2]) - max(left, b[0]) >= 3 for b in prior["boxes"])
            ), None)
            limit = max(0, bottom - search)
            if previous is not None:
                bottoms = [b[3] for b in previous["boxes"] if min(right, b[2]) - max(left, b[0]) >= 3]
                limit = max(limit, max(bottoms) - limit_above)
            boxes.append([left, tall_stroke_top(page, box, limit, scale), right, bottom])
        result.append({**line, "boxes": boxes})
    return result


def plan_words(page, regions):
    lines = [line for region in regions for line in box_region(page, region)]
    lines.sort(key=lambda line: (line["y"], line["boxes"][0][2]), reverse=True)
    return include_tall_strokes(page, lines)


def box_page_words(page, number, existing, *, paragraphs=()):
    if paragraphs:
        proposed = []
        width, height = page.size
        for left, top, right, bottom in paragraphs:
            region = (left * 1000 // width, top * 1000 // height,
                      (right * 1000 + width - 1) // width, (bottom * 1000 + height - 1) // height)
            for line in plan_words(page, [region]):
                boxes = [
                    [max(left, x0), max(top, y0), min(right, x1), min(bottom, y1)]
                    for x0, y0, x1, y1 in line["boxes"]
                    if min(right, x1) - max(left, x0) >= 6 and min(bottom, y1) - max(top, y0) >= 6
                ]
                if boxes:
                    proposed.append({**line, "boxes": boxes})
        proposed.sort(key=lambda line: (line["y"], line["boxes"][0][2]), reverse=True)
    else:
        proposed = plan_words(page, PAGE_REGIONS.get(number, [(55, 60, 950, 935)]))
    if not existing and len(paragraphs) <= 1:
        return proposed

    scale = page.height / 1536
    tolerance = max(5, round(12 * scale))
    lines = [{**line, "boxes": list(line["boxes"])} for line in existing]
    saved_boxes = [box for line in existing for box in line["boxes"]]
    for candidate in proposed:
        additions = []
        for left, top, right, bottom in candidate["boxes"]:
            duplicate = any(
                abs(bottom - old_bottom) <= tolerance
                and max(0, min(right, old_right) - max(left, old_left))
                >= 0.45 * min(right - left, old_right - old_left)
                and min(bottom, old_bottom) > max(top, old_top)
                for old_left, old_top, old_right, old_bottom in saved_boxes
            )
            if not duplicate:
                additions.append([left, top, right, bottom])
        if not additions:
            continue
        nearby = min(lines, key=lambda line: abs(line["y"] - candidate["y"]), default=None)
        if nearby is None or abs(nearby["y"] - candidate["y"]) > tolerance:
            nearby = {"y": candidate["y"], "boxes": []}
            lines.append(nearby)
        nearby["boxes"].extend(additions)
        nearby["boxes"].sort(key=lambda box: box[2], reverse=True)
        saved_boxes.extend(additions)

    lines.sort(key=lambda line: (line["y"], line["boxes"][0][2]), reverse=True)
    return lines


def preview_boxes(page, lines):
    image = page.copy()
    draw = ImageDraw.Draw(image)
    for line in lines:
        for box in line["boxes"]:
            draw.rectangle(box, outline="#ad3321", width=2)
    return image


def word_page_dir(run, number):
    return run / "word-analysis" / f"page-{number:03d}"


def word_selection_dir(run, number, selection):
    key = hashlib.sha256(json.dumps(selection, separators=(",", ":")).encode()).hexdigest()[:12]
    return word_page_dir(run, number) / key


def load_word_plan(run, number):
    root = word_page_dir(run, number)
    active = read_json(root / "active.json").get("key")
    if active and re.fullmatch(r"[0-9a-f]{12}", active):
        output = root / active
    else:
        regions = read_json(root / "last-regions.json")
        if not regions:
            return None, {}
        output = word_selection_dir(run, number, regions)
    return output, read_json(output / "boxes.json")


def save_word_plan(run, number, page, lines, *, paragraphs=None, highlights=None):
    previous, old_plan = load_word_plan(run, number)
    previous_paragraphs = old_plan.get("paragraphs", [])
    paragraphs = previous_paragraphs if paragraphs is None else paragraphs
    plan = {"page": number, "lines": lines, "paragraphs": paragraphs}
    if highlights is None:
        highlights = old_plan.get("highlights", [])
    active_boxes = {tuple(box) for line in lines for box in line["boxes"]}
    highlighted = sorted({tuple(box) for box in highlights} & active_boxes)
    if highlighted:
        plan["highlights"] = [list(box) for box in highlighted]
    if previous is not None and old_plan.get("lines") == lines:
        output = previous
        if paragraphs != previous_paragraphs or plan.get("highlights", []) != old_plan.get("highlights", []):
            old_plan.pop("highlights", None)
            atomic_write(output / "boxes.json", json.dumps({**old_plan, **plan}, indent=2))
    else:
        output = word_selection_dir(run, number, lines)
        output.mkdir(parents=True, exist_ok=True)
        atomic_write(output / "boxes.json", json.dumps(plan, indent=2))
        preview_boxes(page, lines).save(output / "boxes.png")
        if previous is not None and not (output / "words.json").exists():
            saved = read_json(previous / "words.json")
            before = {tuple(entry["box"]): entry for entry in saved.get("words", {}).values()}
            kept = {
                f"{row}-{index}": before[tuple(box)]
                for row, line in enumerate(lines, start=1)
                for index, box in enumerate(line["boxes"], start=1)
                if tuple(box) in before
            }
            if kept:
                atomic_write(output / "words.json", json.dumps({
                    "words": kept, "ids": saved.get("ids", {}),
                }, indent=2))
    atomic_write(word_page_dir(run, number) / "active.json", json.dumps({"key": output.name}))
    return output


def parse_word(result, labels):
    choice = result["choices"][0]
    if choice["finish_reason"] != "stop":
        raise ValueError(f"Qwen4 stopped with {choice['finish_reason']}")
    text = (choice["message"].get("content") or "").strip()
    text = re.sub(r"^\x60\x60\x60[^\n]*\n|\n\x60\x60\x60$", "", text)
    if text == "BLANK":
        return []
    tokens = text.split()
    if not tokens or any(token != "?" and token not in labels for token in tokens):
        raise ValueError("Qwen4 did not return valid glyph labels")
    return tokens


def report_word_progress(page_number, completed, total):
    print(f"PDF page {page_number} · Word boxes {completed}/{total} processed", flush=True)


def read_words(page, lines, run, output, limit, page_number, completed, total):
    state = read_json(run / "transcription.json")
    pilot = read_json(run.parent / "v101-pilot" / "page-003-bottom-line.json")
    saved = read_json(output / "words.json")
    registries = (pilot.get("registry", {}), state.get("registry", {}))
    labels = font_references(FONT)
    chart = reference_chart({}, output, FONT)
    saved.setdefault("words", {})
    remaining = limit
    for row, line in enumerate(lines, start=1):
        for index, box in enumerate(line["boxes"], start=1):
            key = f"{row}-{index}"
            if key in saved["words"]:
                continue
            if remaining == 0:
                return
            crop = page.crop(tuple(box))
            crop = ImageOps.autocontrast(ImageOps.grayscale(crop), cutoff=1)
            factor = min(5, 550 / max(crop.size))
            crop = crop.resize(tuple(max(1, round(size * factor)) for size in crop.size),
                               Image.Resampling.LANCZOS)
            crop = ImageOps.expand(crop.convert("RGB"), 18, fill="#f3eddf")
            print(f"PDF page {page_number} · Sending line {row}, word {index} to local Qwen4", flush=True)
            result = ask_model(crop, chart, prompt=WORD_PROMPT)
            atomic_write(output / f"word-{key}-qwen4.json", json.dumps(result, indent=2))
            entry = {"box": box}
            try:
                tokens = parse_word(result, labels)
            except ValueError as error:
                entry.update({"glyphs": [], "error": str(error)})
            else:
                ids = reserve_glyph_ids(run, registries, tokens)
                entry["glyphs"] = [ids.get(token, token) for token in tokens]
                saved["ids"] = ids
            saved["words"][key] = entry
            atomic_write(output / "words.json", json.dumps(saved, indent=2))
            completed += 1
            report_word_progress(page_number, completed, total)
            outcome = "needs review" if "error" in entry else " ".join(map(str, entry["glyphs"])) or "blank"
            print(f"Saved word {key} on PDF page {page_number} · {outcome}", flush=True)
            if remaining is not None:
                remaining -= 1


def parse_region(value):
    try:
        x0, y0, x1, y1 = map(int, value.split(","))
        if 0 <= x0 < x1 <= 1000 and 0 <= y0 < y1 <= 1000:
            return x0, y0, x1, y1
    except ValueError:
        pass
    raise argparse.ArgumentTypeError("use x0,y0,x1,y1 with coordinates from 0 to 1000")


def analyse_word_plan(run, number, output, lines, *, page=None, preview=False, limit=None):
    with (output / "analysis.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        total = sum(len(line["boxes"]) for line in lines)
        if preview:
            print(f"Boxed {total} candidates on PDF page {number}", flush=True)
            return False
        completed = read_json(output / "words.json").get("words", {})
        missing = sum(
            f"{row}-{index}" not in completed
            for row, line in enumerate(lines, start=1)
            for index in range(1, len(line["boxes"]) + 1)
        )
        report_word_progress(number, total - missing, total)
        if not missing:
            print(f"PDF page {number} · All {total} word boxes already analysed", flush=True)
            return False
        print(f"PDF page {number} · Analysing {missing} of {total} saved word boxes", flush=True)
        if page is None:
            page = render_page(number)
        read_words(page, lines, run, output, limit, number, total - missing, total)
        return True


def saved_word_plans(run, page_count):
    for path in sorted((run / "word-analysis").glob("page-*")):
        match = re.fullmatch(r"page-(\d{3})", path.name)
        if not match:
            continue
        number = int(match[1])
        if 1 <= number <= page_count:
            output, plan = load_word_plan(run, number)
            if output is not None and plan.get("lines"):
                yield number, output, plan["lines"]


def analyse_all_saved_boxes(run, page_count):
    plans = list(saved_word_plans(run, page_count))
    if not plans:
        print("No saved word boxes. Save boxes on a page to use batch analysis.", flush=True)
        return
    print(f"Found saved word boxes on {len(plans)} pages", flush=True)
    analysed = complete = busy = 0
    for number, output, lines in plans:
        try:
            updated = analyse_word_plan(run, number, output, lines)
        except BlockingIOError:
            print(f"PDF page {number} · Already running in another analysis", flush=True)
            busy += 1
        else:
            analysed += updated
            complete += not updated
    print(f"Word analysis finished · {analysed} pages analysed · {complete} already complete · {busy} busy",
          flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--page", type=int)
    selection.add_argument("--all-saved-boxes", action="store_true", help="analyse saved boxes on every page")
    parser.add_argument("--region", type=parse_region, action="append",
                        help="text-only rectangle x0,y0,x1,y1 on a 0–1000 page scale")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--preview", action="store_true", help="draw boxes without sending crops")
    parser.add_argument("--saved-boxes", action="store_true", help="read only the viewer's saved boxes")
    parser.add_argument("--limit", type=int, help="maximum number of new crops to send")
    args = parser.parse_args()
    info = subprocess.check_output(["pdfinfo", str(PDF)], text=True)
    count = int(re.search(r"^Pages:\s+(\d+)", info, re.MULTILINE)[1])
    run = args.output.resolve()
    if args.all_saved_boxes:
        if args.region or args.preview or args.limit is not None:
            parser.error("--all-saved-boxes uses existing plans and takes no region, preview, or limit")
        try:
            analyse_all_saved_boxes(run, count)
        except (OSError, RuntimeError, ValueError) as error:
            parser.exit(1, f"Word analysis stopped: {error}\n")
        return
    if not 1 <= args.page <= count or (args.limit is not None and args.limit < 1):
        parser.error("select an existing page and a positive word limit")
    page = None
    if args.saved_boxes:
        output, plan = load_word_plan(run, args.page)
        lines = plan.get("lines", [])
        if not lines:
            parser.error("draw some word boxes in the viewer first")
    else:
        regions = args.region or PAGE_REGIONS.get(args.page)
        if not regions:
            parser.error("specify at least one text-only region on this page")
        page = render_page(args.page)
        lines = plan_words(page, regions)
        output = save_word_plan(run, args.page, page, lines)
    try:
        if analyse_word_plan(run, args.page, output, lines, page=page, preview=args.preview, limit=args.limit):
            print("Word analysis finished for this selection", flush=True)
    except BlockingIOError:
        parser.exit(1, "Word analysis is already running on this page.\n")
    except (OSError, RuntimeError, ValueError) as error:
        parser.exit(1, f"Word analysis stopped: {error}\n")


if __name__ == "__main__":
    main()
