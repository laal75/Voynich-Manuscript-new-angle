#!/usr/bin/env python3
"""Send Voynich page images to the local LM Studio Qwen4 model."""

import argparse
import base64
import fcntl
import hashlib
import io
import json
import re
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

from fontTools.ttLib import TTFont
from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageFont, ImageOps


ROOT = Path(__file__).resolve().parent
PDF = ROOT / "Voynich_Manuscript.pdf"
MODEL = "qwen/qwen4-35b-a3b"
ENDPOINT = "http://127.0.0.1:1234/v1/chat/completions"
PROMPT = """The first image is a scanned Voynich Manuscript page. The second image
is a visual glyph reference chart. Transcribe the shapes you actually see.
Start at the bottom of the page and proceed upward. Start at the rightmost
written mark of each line and traverse that line from right to left. Keep the
glyphs in that order even inside a word. Read isolated manuscript labels too.
Ignore artwork, printed annotations, and marks you cannot identify as writing.

Put each handwritten line on its own output line as:
y: token token token
y is the estimated vertical center of that line, on a scale from 0 at the
top edge to 1000 at the bottom edge of the first image. Values must descend.
Use the reference chart labels (C followed by digits or G followed by digits)
as tokens. Match the shape before choosing a label. Repeat the same token
for every occurrence of the same glyph; the chart shows the spacing and
shape of each reference independently. Preserve word gaps with |.
For a clearly distinct, new glyph, use N1, N2, etc., and reuse that token for
any other occurrence of the same shape on this page. After the transcription,
give one line for each such glyph as N1: x0 y0 x1 y1, the bounding box of a
single exemplar on the first image, using the same normalized 0–1000 scale
on both axes. If the glyph is hard to distinguish, use ? for that glyph.
Return only the transcription and exemplar lines. Return BLANK only if no
manuscript writing is visible. Never supply guessed words or fill missing text."""


def atomic_write(path, data):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(data, encoding="utf-8")
    temp.replace(path)


def render_page(number):
    with tempfile.TemporaryDirectory() as directory:
        target = Path(directory) / "page"
        subprocess.run(
            ["pdftoppm", "-f", str(number), "-l", str(number), "-r", "600",
             "-jpeg", "-jpegopt", "quality=95", "-singlefile", str(PDF), str(target)],
            check=True,
        )
        with Image.open(target.with_suffix(".jpg")) as image:
            return image.convert("RGB")


def improve_contrast(page):
    gray = ImageOps.grayscale(page)
    background = gray.filter(ImageFilter.GaussianBlur(radius=12))
    isolated_ink = ImageChops.subtract(background, gray)
    return ImageOps.invert(isolated_ink.point(lambda value: min(255, 4 * value))).convert("RGB")


def font_references(path):
    with TTFont(path) as font:
        characters = [
            chr(codepoint) for codepoint in sorted(font.getBestCmap())
            if not chr(codepoint).isspace()
        ]
    return {f"V{index}": character for index, character in enumerate(characters, start=1)}


def reference_chart(registry, output, font_path=None):
    font = None
    if font_path:
        glyphs = font_references(font_path)
        font = ImageFont.truetype(str(font_path), 52)
    else:
        glyphs = {
            f"C{index}": ROOT / "Letters" / "Currier" / f"{index}.gif"
            for index in range(1, 39)
        }
    glyphs.update({
        label: output / entry["crop"]
        for label, entry in registry.items() if "crop" in entry
    })
    chart = Image.new("RGB", (880, 116 * ((len(glyphs) + 7) // 8)), "white")
    draw = ImageDraw.Draw(chart)
    label_font = ImageFont.truetype("DejaVuSans.ttf", 23)
    for index, (label, source) in enumerate(glyphs.items()):
        x, y = 110 * (index % 8), 116 * (index // 8)
        if label.startswith("V"):
            glyph = Image.new("L", (85, 68), "white")
            ImageDraw.Draw(glyph).text((42, 51), source, font=font, fill="black", anchor="ms")
        else:
            with Image.open(source) as image:
                glyph = image.convert("L")
        if label.startswith("C"):
            ink = ImageChops.invert(glyph).getbbox()
            if ink:
                glyph = glyph.crop(ink)
        glyph.thumbnail((85, 68))
        if label.startswith("C") and max(glyph.size) < 70:
            ratio = 70 / max(glyph.size)
            glyph = glyph.resize(tuple(round(size * ratio) for size in glyph.size))
            glyph.thumbnail((85, 68))
        draw.rectangle((x, y, x + 109, y + 115), outline="#d0d0d0")
        chart.paste(glyph, (x + (110 - glyph.width) // 2, y + 6))
        draw.text((x + 55, y + 92), label, fill="black", font=label_font, anchor="mm")
    return chart


def image_part(image, fmt):
    data = io.BytesIO()
    image.save(data, fmt, quality=95)
    encoded = base64.b64encode(data.getvalue()).decode("ascii")
    return {"type": "image_url", "image_url": {"url": f"data:image/{fmt.lower()};base64,{encoded}"}}


def ask_model(page, references, retry_note="", font_path=None, *, prompt=None):
    if prompt is None:
        prompt = PROMPT.replace("C followed by digits", "V followed by digits") if font_path else PROMPT
    payload = {
        "model": MODEL,
        "temperature": 0.1,
        "max_tokens": 13000,
        "reasoning_effort": "none",
        "messages": [{"role": "user", "content": [
            {"type": "text", "text": prompt + retry_note},
            image_part(page, "jpeg"),
            image_part(references, "png"),
        ]}],
    }
    request = urllib.request.Request(
        ENDPOINT, data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    try:
        local = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with local.open(request, timeout=1800) as response:
            result = json.load(response)
    except urllib.error.HTTPError as error:
        raise RuntimeError(f"LM Studio returned HTTP {error.code}: {error.read().decode()}") from error
    except urllib.error.URLError as error:
        raise RuntimeError(f"Could not reach the local LM Studio server at port 1234 ({error.reason}).") from error
    if result.get("model") != MODEL:
        raise ValueError(f"Expected {MODEL}, received {result.get('model')!r}")
    return result


def parse_response(result):
    choice = result["choices"][0]
    if choice["finish_reason"] != "stop":
        raise ValueError(f"Qwen4 stopped with {choice['finish_reason']!r}")
    body = choice["message"]["content"].strip()
    body = re.sub(r"^\x60\x60\x60[^\n]*\n|\n\x60\x60\x60$", "", body)
    if body == "BLANK":
        return [], {}
    lines, exemplars = [], {}
    for line in body.splitlines():
        if not line.strip():
            continue
        key, sep, values = line.partition(":")
        key = key.strip()
        if not sep or not values.strip():
            raise ValueError(f"Invalid output line {line!r}")
        if re.fullmatch(r"N[1-9]\d*", key):
            box = tuple(map(int, values.split()))
            if len(box) != 4 or key in exemplars:
                raise ValueError(f"Invalid exemplar {line!r}")
            x0, y0, x1, y1 = box
            if not (0 <= x0 < x1 <= 1000 and 0 <= y0 < y1 <= 1000):
                raise ValueError(f"Invalid exemplar coordinates {line!r}")
            exemplars[key] = box
        else:
            y = int(key)
            tokens = values.split()
            if not 0 <= y <= 1000 or (lines and y > lines[-1][0]):
                raise ValueError(f"Lines are not in bottom-to-top order at {line!r}")
            if any(not re.fullmatch(r"[CGNV][1-9]\d*|[?|]", token) for token in tokens):
                raise ValueError(f"Invalid glyph tokens in {line!r}")
            lines.append((y, tokens))
    if not lines:
        raise ValueError("Qwen4 returned no transcription lines")
    return lines, exemplars


def pixel_box(box, page):
    x0, y0, x1, y1 = box
    return (x0 * page.width // 1000, y0 * page.height // 1000,
            (x1 * page.width + 999) // 1000, (y1 * page.height + 999) // 1000)


def number_page(number, page, lines, exemplars, registry, output, review_prefix=None,
                font_labels=None):
    bounds = {}
    numbered_lines = []
    for index, (y, tokens) in enumerate(lines):
        numbered = []
        for token in tokens:
            if token.startswith("N"):
                if token not in exemplars:
                    token = "?"
                else:
                    if token not in bounds:
                        canonical = f"G{len(registry) + 1}"
                        box = exemplars[token]
                        crop = f"glyph-{len(registry) + 1:04d}.png"
                        page.crop(pixel_box(box, page)).save(output / crop)
                        registry[canonical] = {
                            "id": len(registry) + 1, "page": number, "box": box, "crop": crop,
                        }
                        bounds[token] = canonical
                    token = bounds[token]
            if token in {"?", "|"}:
                numbered.append(token)
                continue
            if token not in registry:
                if font_labels is not None:
                    known = token in font_labels
                else:
                    known = token.startswith("C") and 1 <= int(token[1:]) <= 38
                if not known:
                    raise ValueError(f"Qwen4 used an unknown reference {token}")
                registry[token] = {"id": len(registry) + 1, "page": number}
            numbered.append(registry[token]["id"])
        crop = None
        if "?" in numbered:
            lower = (lines[index - 1][0] + y) // 2 if index else y + 15
            upper = (lines[index + 1][0] + y) // 2 if index + 1 < len(lines) else y - 15
            upper = max(0, min(upper, y - 8))
            lower = min(1000, max(lower, y + 8))
            prefix = review_prefix or f"page-{number:03d}"
            crop = f"{prefix}-line-{index + 1:02d}-review.png"
            page.crop(pixel_box((0, upper, 1000, lower), page)).save(output / crop)
        numbered_lines.append({"y": y, "glyphs": numbered, "review_crop": crop})
    return numbered_lines


def transcribe_page_three_in_sections(page, registry, output, font_path=None, suffix=""):
    # The first written folio has faint ink and four vertically separated blocks.
    # Crop the blocks from bottom to top without rotating any glyphs.
    sections = [(65, 630, 855, 830), (65, 350, 855, 630),
                (65, 242, 855, 350), (65, 78, 855, 242)]
    enhanced = improve_contrast(page)
    numbered_lines = []
    for index, (left, top, right, bottom) in enumerate(sections, start=1):
        area = pixel_box((left, top, right, bottom), page)
        region = enhanced.crop(area)
        region = region.resize(
            (round(region.width * 1.65), round(region.height * 1.65)),
            Image.Resampling.LANCZOS,
        )
        print(f"Sending zoomed section {index}/{len(sections)} of PDF page 3", flush=True)
        raw_file = output / f"page-003-section-{index}-qwen4{suffix}.json"
        if raw_file.exists():
            result = json.loads(raw_file.read_text())
        else:
            result = ask_model(
                region,
                reference_chart(registry, output, font_path),
                "\nThe first image is one enlarged manuscript text block cut from PDF "
                "page 3. There is Voynich handwriting in this block. Match distinctive "
                "shapes and repeated marks to the chart, right to left within each line. "
                "Report coordinates relative to the cropped image. A sample format line "
                "is 825: ? ? | ?. Use a colon in the same position in every line.",
                font_path,
            )
            atomic_write(raw_file, json.dumps(result, indent=2))
        lines, exemplars = parse_response(result)
        region_lines = number_page(
            3, region, lines, exemplars, registry, output,
            review_prefix=f"page-003-section-{index}",
            font_labels=font_references(font_path) if font_path else None,
        )
        for line in region_lines:
            line["section"] = index
            line["y"] = top + round(line["y"] * (bottom - top) / 1000)
        numbered_lines.extend(region_lines)
    return numbered_lines


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", type=int, default=3)
    parser.add_argument("--end", type=int)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--zoom-page-3", action="store_true")
    parser.add_argument("--font", type=Path)
    parser.add_argument("--fresh", action="store_true", help="retry unfinished pages with new model requests")
    parser.add_argument("--keep-going", action="store_true", help="record page failures and continue the range")
    args = parser.parse_args()
    info = subprocess.check_output(["pdfinfo", str(PDF)], text=True)
    page_count = int(re.search(r"^Pages:\s+(\d+)", info, re.MULTILINE)[1])
    end = args.end if args.end is not None else page_count
    if not 1 <= args.start <= end <= page_count:
        parser.error(f"page range must fall within 1–{page_count}")
    default_output = ROOT / "qwen4_transcription"
    if args.font:
        default_output = default_output / args.font.stem
    output = (args.output or default_output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    with (output / "analysis.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.exit(1, "Analysis is already running for this output folder.\n")
        try:
            run_analysis(args, end, output)
        except (OSError, RuntimeError, ValueError) as error:
            parser.exit(1, f"Analysis stopped: {error}\n")


class UnidentifiedPage(ValueError):
    def __init__(self, number, lines):
        super().__init__(f"Qwen4 found no identifiable glyphs on PDF page {number}")
        self.lines = lines


def save_review_draft(state, state_file, output, number, lines):
    drafts = state.setdefault("drafts", {})
    if str(number) not in drafts and str(number) not in state["pages"]:
        drafts[str(number)] = number_page(
            number, render_page(number), lines, {}, state["registry"].copy(), output,
            review_prefix=f"draft-page-{number:03d}",
        )
    atomic_write(state_file, json.dumps(state, indent=2))


def run_analysis(args, end, output):
    state_file = output / "transcription.json"
    with PDF.open("rb") as source:
        manuscript = hashlib.file_digest(source, "sha256").hexdigest()
    settings = {"model": MODEL, "pdf_sha256": manuscript, "first_pdf_page": args.start}
    font_labels = None
    if args.font:
        font_labels = font_references(args.font)
        with args.font.open("rb") as source:
            settings["font_sha256"] = hashlib.file_digest(source, "sha256").hexdigest()
    state = {"settings": settings, "registry": {}, "pages": {}}
    if state_file.exists():
        state = json.loads(state_file.read_text())
        stored = state["settings"]
        if any(stored.get(key) != settings.get(key) for key in ("model", "pdf_sha256", "font_sha256")):
            raise ValueError("output already belongs to a run with different inputs")
    if font_labels is not None:
        atomic_write(output / "font-reference.json", json.dumps(font_labels, indent=2))
    suffix = f"-fresh-{time.time_ns()}" if args.fresh else ""
    saved = skipped = failed = 0
    for number in range(args.start, end + 1):
        if str(number) in state["pages"]:
            skipped += 1
            continue
        print(f"Sending PDF page {number} to {MODEL}", flush=True)
        try:
            registry, numbered = analyse_page(
                number, state["registry"], output, args.font, font_labels, suffix, args.zoom_page_3
            )
            save_page(state, state_file, output, number, registry, numbered)
        except ValueError as error:
            if not args.keep_going:
                raise
            state.setdefault("failures", {})[str(number)] = str(error)
            if isinstance(error, UnidentifiedPage):
                save_review_draft(state, state_file, output, number, error.lines)
            else:
                atomic_write(state_file, json.dumps(state, indent=2))
            print(f"PDF page {number} needs review: {error}", flush=True)
            failed += 1
        else:
            saved += 1
    print(f"Analysis finished · {saved} saved · {skipped} already saved · {failed} need review", flush=True)


def analyse_page(number, previous_registry, output, font_path, font_labels, suffix, zoom_page_three):
    page = render_page(number)
    if number == 3 and zoom_page_three:
        registry = previous_registry.copy()
        return registry, transcribe_page_three_in_sections(page, registry, output, font_path, suffix)

    references = reference_chart(previous_registry, output, font_path)
    retry_note = ""
    draft = None
    for attempt in range(1, 4):
        trial = "" if attempt == 1 else f"-attempt-{attempt}"
        raw_file = output / f"page-{number:03d}-qwen4{suffix}{trial}.json"
        if raw_file.exists():
            result = json.loads(raw_file.read_text())
        else:
            source_image = improve_contrast(page) if attempt > 1 else page
            result = ask_model(source_image, references, retry_note, font_path)
            atomic_write(raw_file, json.dumps(result, indent=2))
        try:
            lines, exemplars = parse_response(result)
            if lines and all(token in {"?", "|"} for _, tokens in lines for token in tokens):
                if any("?" in tokens for _, tokens in lines):
                    draft = lines
                raise ValueError(f"Qwen4 found no identifiable glyphs on PDF page {number}")
            registry = previous_registry.copy()
            numbered = number_page(number, page, lines, exemplars, registry, output, font_labels=font_labels)
            validate_numbered_page(number, numbered)
            return registry, numbered
        except ValueError as error:
            if attempt == 3:
                if draft is not None:
                    raise UnidentifiedPage(number, draft) from error
                raise
            print(f"Retrying PDF page {number}: {error}", flush=True)
            retry_note = (
                "\nThis retry uses a contrast-enhanced scan. The handwriting may "
                "resemble Latin cursive; still classify each visible handwritten shape "
                "by the chart. If a line is visible but some or all of its glyphs are "
                "unclear, give its y position and use ? for each visible unclear mark. "
                "Do not give a narrative assessment. Start directly with the lowest "
                "line's y value and colon."
            )


def validate_numbered_page(number, numbered):
    if (numbered or number == 3) and not any(
        isinstance(glyph, int) for line in numbered for glyph in line["glyphs"]
    ):
        raise ValueError(f"Qwen4 found no identifiable glyphs on PDF page {number}")


def save_page(state, state_file, output, number, registry, numbered):
    validate_numbered_page(number, numbered)
    state["registry"] = registry
    state["pages"][str(number)] = numbered
    state.get("failures", {}).pop(str(number), None)
    atomic_write(state_file, json.dumps(state, indent=2))
    text = "".join(
        f"PDF page {page_number}\n"
        + "".join(" ".join(map(str, line["glyphs"])) + "\n" for line in entry)
        + "\n"
        for page_number, entry in sorted(state["pages"].items(), key=lambda item: int(item[0]))
    )
    atomic_write(output / "glyphs.txt", text)
    print(f"Saved PDF page {number}: {len(numbered)} lines, {len(registry)} IDs", flush=True)


if __name__ == "__main__":
    main()
