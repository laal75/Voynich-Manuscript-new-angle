"""Persistent, source-specific glyph corrections for the transcription viewer."""

import fcntl
import hashlib
import json
import os

from transcribe_qwen4 import atomic_write


def read_json(path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}


def source_key(kind, page_number, source):
    encoded = json.dumps(source, sort_keys=True, separators=(",", ":")).encode()
    return f"{kind}:{page_number}:{hashlib.sha256(encoded).hexdigest()}"


def put_id(ids, reference, preferred=None, used=None):
    if reference in ids:
        return
    used = used if used is not None else set(ids.values())
    number = preferred if preferred is not None and preferred not in used else max(used, default=0) + 1
    ids[reference] = number
    used.add(number)


def merge_ids(review, registries):
    ids = review.get("ids", {}).copy()
    used = set(ids.values())
    for registry in registries:
        for reference, entry in sorted(registry.items(), key=lambda item: item[1]["id"]):
            put_id(ids, reference, entry["id"], used)
    return ids


def save_correction(run, registries, source, line, position, reference):
    run.mkdir(parents=True, exist_ok=True)
    path = run / "corrections.json"
    # Keep simultaneous viewer windows from overwriting one another's edits.
    directory = os.open(run, os.O_RDONLY)
    try:
        fcntl.flock(directory, fcntl.LOCK_EX)
        review = read_json(path)
        ids = merge_ids(review, registries)
        if reference is not None and reference != "?":
            put_id(ids, reference)
        corrections = review.setdefault("sources", {}).setdefault(source, {})
        key = f"{line}:{position}"
        if reference is None:
            corrections.pop(key, None)
        else:
            corrections[key] = reference
        review["ids"] = ids
        atomic_write(path, json.dumps(review, indent=2) + "\n")
    finally:
        os.close(directory)


def reserve_glyph_ids(run, registries, references):
    run.mkdir(parents=True, exist_ok=True)
    path = run / "corrections.json"
    directory = os.open(run, os.O_RDONLY)
    try:
        fcntl.flock(directory, fcntl.LOCK_EX)
        review = read_json(path)
        ids = merge_ids(review, registries)
        for reference in references:
            if reference != "?":
                put_id(ids, reference)
        if ids != review.get("ids", {}):
            review["ids"] = ids
            atomic_write(path, json.dumps(review, indent=2) + "\n")
        return ids
    finally:
        os.close(directory)


def glyph_override(corrections, ids, line, position, glyph):
    if glyph == "|":
        return None
    reference = corrections.get(f"{line}:{position}")
    return reference if reference == "?" or reference in ids else None


def apply_corrections(lines, registry, ids, corrections):
    references = {entry["id"]: reference for reference, entry in registry.items()}
    adjusted = []
    for line_index, line in enumerate(lines):
        mapped = []
        for position, glyph in enumerate(line):
            override = glyph_override(corrections, ids, line_index, position, glyph)
            if override == "?":
                mapped.append("?")
            else:
                reference = override if override is not None else references.get(glyph)
                mapped.append(ids.get(reference, glyph))
        adjusted.append(mapped)
    return adjusted
