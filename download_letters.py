#!/usr/bin/env python3
"""
download_letters.py — fetch the glyph-set images referenced by
https://www.voynich.nu/transcr.html and organise them into Letters/<set>/.

The page defines no <table> elements (the "tables" are styled divs), so
images are discovered generically (every src/href pointing at an image file)
and classified by URL-path rules in RULES below. Edit RULES to re-map sets.

Usage:
    python3 download_letters.py           # download anything missing
    python3 download_letters.py --force   # re-download everything
"""

import csv
import hashlib
import re
import sys
import time
import urllib.request
from pathlib import Path
from urllib.parse import urljoin

BASE_PAGE = "https://www.voynich.nu/transcr.html"
OUT_DIR = Path(__file__).resolve().parent / "Letters"
UA = "Mozilla/5.0 (X11; Linux x86_64) voynich-research/1.0 (contact: local research)"

# (url-pattern, set-folder, table-caption) — first match wins.
# A None set means "skip". Anything unmatched lands in "misc" (never dropped).
RULES = [
    (r"img/eva/",        "Currier",    "Table 1: definition of the main historic alphabets (Bennett/FSG/Currier)"),
    (r"reeds_wn",        "Reeds-rare", "Table 2: early identification of rare characters in the MS (Reeds X1-X128)"),
    (r"eva01",           "Eva",        "Tables 3-4: Basic Eva / Extended Eva character sets"),
    (r"v101",            "v101",       "Tables 6-7: v101 basic/extended character sets (+ original GC tables)"),
    (r"extra/img/",      "Figures",    "Page figures (diagrams, not glyph sets)"),
    (r"img/btn/",        None,          "site navigation buttons (skipped)"),
]

IMG_EXT = re.compile(r"\.(gif|jpe?g|png)(\?|#|$)", re.I)
REF = re.compile(r"""(?:src|href)\s*=\s*["']([^"']+)["']""", re.I)


def classify(url: str):
    for pattern, folder, caption in RULES:
        if re.search(pattern, url, re.I):
            return folder, caption
    return "misc", "unclassified"


def fetch(url: str, timeout: int = 30, retries: int = 3) -> bytes:
    last_err = None
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read()
        except Exception as e:  # noqa: BLE001 — report and retry
            last_err = e
            if attempt < retries:
                time.sleep(1.5 * attempt)
    raise RuntimeError(f"failed after {retries} attempts: {url}: {last_err}")


def main() -> int:
    force = "--force" in sys.argv[1:]

    print(f"fetching page: {BASE_PAGE}")
    html = fetch(BASE_PAGE).decode("utf-8", errors="replace")

    # Discover every image reference on the page (src and href, any case).
    urls = []
    seen = set()
    for ref in REF.findall(html):
        url = urljoin(BASE_PAGE, ref.strip())
        if not IMG_EXT.search(url) or url in seen:
            continue
        seen.add(url)
        urls.append(url)

    if not urls:
        print("ERROR: no image references found — page layout may have changed.", file=sys.stderr)
        return 1

    OUT_DIR.mkdir(exist_ok=True)
    manifest_path = OUT_DIR / "MANIFEST.csv"
    rows = []
    errors = []

    for url in sorted(urls):
        folder, caption = classify(url)
        if folder is None:
            continue
        name = url.rsplit("/", 1)[-1].split("?")[0]
        dest_dir = OUT_DIR / folder
        dest_dir.mkdir(exist_ok=True)
        dest = dest_dir / name

        # Guard against two different URLs mapping onto one filename.
        if dest.exists() and not force:
            data = dest.read_bytes()
            status = "cached"
        else:
            try:
                data = fetch(url)
                dest.write_bytes(data)
                status = "downloaded"
            except Exception as e:  # noqa: BLE001
                errors.append(f"{url}: {e}")
                continue
            time.sleep(0.15)  # be polite

        rows.append({
            "set": folder,
            "filename": name,
            "source_url": url,
            "table": caption,
            "bytes": len(data),
            "sha256": hashlib.sha256(data).hexdigest()[:16],
            "status": status,
        })

    # Write manifest (merge with existing rows for sets we didn't touch this run? No:
    # this run discovers the full set from the live page, so rewrite it.)
    with manifest_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["set", "filename", "source_url", "table", "bytes", "sha256", "status"])
        w.writeheader()
        w.writerows(rows)

    # Summary
    counts = {}
    for r in rows:
        counts[r["set"]] = counts.get(r["set"], 0) + 1
    print(f"\nwrote {manifest_path}")
    for folder in sorted(counts):
        print(f"  Letters/{folder}/: {counts[folder]} file(s)")
    if errors:
        print(f"\n{len(errors)} error(s):", file=sys.stderr)
        for e in errors:
            print(f"  {e}", file=sys.stderr)
        return 1
    print("\nOK — no errors.")
    return 0


if __name__ == "__main__":
    sys.exit(main())