#!/usr/bin/env python3
"""
rename_currier.py — rename the 38 glyph GIFs in Letters/Currier/ to plain
numbers 1.gif .. 38.gif, in alphabetical order of their original names.

Writes Letters/Currier/mapping.csv (number <-> original name) and updates the
filename column of Letters/MANIFEST.csv so everything stays consistent.

Idempotent: re-running when files are already numeric is a no-op. If
download_letters.py is re-run and re-adds letter-named files, running this
again restores the numbered state.
"""

import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CURRIER = ROOT / "Letters" / "Currier"
MANIFEST = ROOT / "Letters" / "MANIFEST.csv"
MAPPING = CURRIER / "mapping.csv"


def main() -> int:
    if not CURRIER.is_dir():
        print(f"ERROR: {CURRIER} not found — run download_letters.py first.", file=sys.stderr)
        return 1

    gifs = sorted(CURRIER.glob("*.gif"), key=lambda p: p.stem)
    letter_named = [p for p in gifs if not p.stem.isdigit()]

    if not letter_named:
        print("Already renamed — nothing to do.")
        return 0
    if len(letter_named) != 38:
        print(f"ERROR: expected 38 letter-named glyphs, found {len(letter_named)}. Aborting.", file=sys.stderr)
        return 1

    old_to_new = {}
    for n, p in enumerate(letter_named, start=1):
        new_name = f"{n}.gif"
        p.rename(CURRIER / new_name)
        old_to_new[p.name] = new_name
        print(f"  {p.name} -> {new_name}")

    with MAPPING.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["number", "original_name"])
        for old, new in sorted(old_to_new.items(), key=lambda kv: int(kv[1][:-4])):
            w.writerow([new[:-4], old])

    # Keep MANIFEST.csv consistent with the renamed files.
    if MANIFEST.exists():
        with MANIFEST.open(newline="") as f:
            reader = csv.DictReader(f)
            fields = reader.fieldnames
            manifest_rows = list(reader)
        for r in manifest_rows:
            if r["set"] == "Currier" and r["filename"] in old_to_new:
                r["filename"] = old_to_new[r["filename"]]
        with MANIFEST.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(manifest_rows)
        print(f"updated {MANIFEST}")

    print(f"\nRenamed {len(old_to_new)} files; mapping in {MAPPING}")
    return 0


if __name__ == "__main__":
    sys.exit(main())