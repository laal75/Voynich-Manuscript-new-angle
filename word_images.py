"""Reorder, orient and export images of the saved Voynich word boxes."""

import json
import math
import queue
import subprocess
import tempfile
import threading
import tkinter as tk
from collections import Counter
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

from PIL import Image, ImageOps, ImageTk

from glyph_review import read_json
from transcribe_qwen4 import atomic_write, render_page
from transcribe_words import saved_word_plans
from word_page_layout import WordPageLayout


ORDER_FILE = "word-image-order.json"


@dataclass(frozen=True)
class WordImage:
    key: str
    page: int
    line: int
    word: int
    box: tuple
    angle: int = 0
    mirrored: bool = False

    def rotate(self, clockwise):
        direction = -1 if self.mirrored else 1
        return replace(self, angle=(self.angle + clockwise * direction) % 360)

    def image(self, page_image):
        crop = page_image.crop(self.box)
        if self.angle:
            if self.angle % 90:
                crop = crop.convert("RGBA").rotate(-self.angle, resample=Image.Resampling.BICUBIC, expand=True)
            else:
                crop = crop.rotate(-self.angle, expand=True)
        if self.mirrored:
            crop = ImageOps.mirror(crop)
        return crop


def load_word_images(run, page_count):
    images = {}
    occurrences = Counter()
    for page, _, lines in saved_word_plans(run, page_count):
        for line_num, line in enumerate(lines, start=1):
            for word, box in enumerate(line["boxes"], start=1):
                position = (page, *box)
                occurrences[position] += 1
                key = ":".join(map(str, (*position, occurrences[position])))
                images[key] = WordImage(key, page, line_num, word, tuple(box))
    ordered = []
    for entry in read_json(run / ORDER_FILE).get("images", []):
        image = images.pop(entry["key"], None)
        if image is not None:
            ordered.append(replace(image, angle=entry["angle"], mirrored=entry["mirrored"]))
    ordered.extend(images.values())
    return ordered


def save_word_image_order(run, images):
    run.mkdir(parents=True, exist_ok=True)
    data = {"images": [
        {"key": entry.key, "angle": entry.angle, "mirrored": entry.mirrored} for entry in images
    ]}
    atomic_write(run / ORDER_FILE, json.dumps(data, indent=2) + "\n")


def export_word_images(destination, images):
    if not images:
        raise ValueError("There are no saved word boxes to export.")
    folder = Path(tempfile.mkdtemp(prefix="voynich-word-images-", dir=destination))
    page_image = lru_cache(maxsize=3)(render_page)
    entries = []
    for sequence, item in enumerate(images, start=1):
        filename = f"{sequence:05d}.png"
        item.image(page_image(item.page)).save(folder / filename)
        entries.append({
            "image": filename, "pdf_page": item.page, "line": item.line, "word": item.word,
            "source_box_pixels": item.box, "clockwise_degrees": item.angle,
            "mirrored_after_rotation": item.mirrored,
        })
    atomic_write(folder / "manifest.json", json.dumps(entries, indent=2) + "\n")
    return folder


class WordImageGallery:
    def __init__(self, parent, run, page_count):
        self.run = run
        self.page_count = page_count
        self.images = []
        self.render = lru_cache(maxsize=3)(render_page)
        self.photo = None
        self.export_status = queue.SimpleQueue()
        self.exporting = False
        self.page_layout = None
        self.window = tk.Toplevel(parent, background=parent.cget("background"))
        self.window.title("Word images")
        self.window.geometry("860x670")
        self.window.minsize(630, 440)
        self.window.bind("<Escape>", lambda event: self.window.destroy())

        header = ttk.Frame(self.window, padding=(16, 12))
        header.pack(fill="x")
        ttk.Label(header, text="Word images", style="Title.TLabel").pack(side="left")
        self.export_button = ttk.Button(header, text="Export PNGs", command=self.export)
        self.export_button.pack(side="right")
        ttk.Button(header, text="Page layout", command=self.open_page_layout).pack(side="right", padx=(0, 6))
        ttk.Button(header, text="Refresh", command=self.refresh).pack(side="right", padx=(0, 6))
        self.status = ttk.Label(self.window, padding=(16, 8), wraplength=800)
        self.status.pack(fill="x", side="bottom")

        panels = ttk.Panedwindow(self.window, orient="horizontal")
        panels.pack(fill="both", expand=True, padx=16)
        listing = ttk.Frame(panels, style="Panel.TFrame", padding=8)
        detail = ttk.Frame(panels, style="Panel.TFrame", padding=8)
        panels.add(listing, weight=2)
        panels.add(detail, weight=3)

        reorder = ttk.Frame(listing, style="Panel.TFrame")
        reorder.pack(fill="x", pady=(0, 8))
        for label, command in (
            ("↑", lambda: self.move(-1)), ("↓", lambda: self.move(1)), ("Reverse list", self.reverse),
        ):
            ttk.Button(reorder, text=label, command=command).pack(side="left", padx=(0, 4))

        self.tree = ttk.Treeview(listing, columns=("order", "page", "line", "word"),
                                 show="headings", selectmode="browse", style="Coverage.Treeview")
        for key, width in (("order", 55), ("page", 54), ("line", 50), ("word", 55)):
            self.tree.heading(key, text=key.title())
            self.tree.column(key, width=width, minwidth=40, anchor="center")
        scrollbar = ttk.Scrollbar(listing, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=scrollbar.set)
        scrollbar.pack(side="right", fill="y")
        self.tree.pack(fill="both", expand=True)
        self.tree.bind("<<TreeviewSelect>>", lambda event: self.show_selected())
        self.tree.bind("<Control-Up>", lambda event: self.move(-1))
        self.tree.bind("<Control-Down>", lambda event: self.move(1))

        self.description = ttk.Label(detail, style="Heading.TLabel", padding=(4, 8))
        self.description.pack(fill="x")
        self.preview = ttk.Label(detail, anchor="center", style="Panel.TLabel")
        self.preview.pack(fill="both", expand=True)
        self.preview.bind("<Configure>", lambda event: self.show_selected())
        rotate = ttk.Frame(detail, style="Panel.TFrame")
        rotate.pack(fill="x", pady=(8, 4))
        flip = ttk.Frame(detail, style="Panel.TFrame")
        flip.pack(fill="x", pady=(0, 4))
        for bar, label, command in (
            (rotate, "Left 90°", lambda image: image.rotate(-90)),
            (rotate, "180°", lambda image: image.rotate(180)),
            (rotate, "Right 90°", lambda image: image.rotate(90)),
            (flip, "Flip left/right", lambda image: replace(image, mirrored=not image.mirrored)),
            (flip, "Flip top/bottom", lambda image: replace(
                image, angle=(image.angle + 180) % 360, mirrored=not image.mirrored
            )),
            (flip, "Reset", lambda image: replace(image, angle=0, mirrored=False)),
        ):
            ttk.Button(bar, text=label, command=lambda action=command: self.transform(action)).pack(
                side="left", padx=(0, 4)
            )
        angle = ttk.Frame(detail, style="Panel.TFrame")
        angle.pack(fill="x")
        self.angle_entry = ttk.Entry(angle, width=7)
        self.angle_entry.pack(side="left", padx=(0, 4))
        self.angle_entry.insert(0, "0")
        self.angle_entry.bind("<Return>", lambda event: self.rotate_by_angle())
        ttk.Button(angle, text="Rotate by degrees", command=self.rotate_by_angle).pack(side="left")
        self.refresh()

    def refresh(self):
        selected = self.tree.selection()
        self.images = load_word_images(self.run, self.page_count)
        self.update_list(selected[0] if selected else None)
        self.status.configure(text=f"{len(self.images)} saved word boxes")

    def open_page_layout(self):
        index = self.selected_index()
        number = self.images[index].page if index is not None else None
        if self.page_layout is None or not self.page_layout.window.winfo_exists():
            self.page_layout = WordPageLayout(self.window, self.run, self.page_count, number)
        else:
            self.page_layout.refresh(number)
        self.page_layout.window.lift()
        self.page_layout.window.focus_set()

    def update_list(self, key=None):
        self.tree.delete(*self.tree.get_children())
        for order, item in enumerate(self.images, start=1):
            self.tree.insert("", "end", iid=item.key, values=(order, item.page, item.line, item.word))
        if self.images:
            key = key if key and self.tree.exists(key) else self.images[0].key
            self.tree.selection_set(key)
            self.tree.focus(key)
            self.tree.see(key)
        self.export_button.configure(state="normal" if self.images and not self.exporting else "disabled")
        self.show_selected()

    def selected_index(self):
        selected = self.tree.selection()
        return self.tree.index(selected[0]) if selected else None

    def show_selected(self):
        index = self.selected_index()
        if index is None:
            self.description.configure(text="No saved word boxes")
            self.preview.configure(image="")
            self.photo = None
            return
        item = self.images[index]
        self.description.configure(text=f"PDF page {item.page} · Line {item.line} · Word {item.word}")
        crop = item.image(self.render(item.page))
        width, height = self.preview.winfo_width() - 24, self.preview.winfo_height() - 24
        if width <= 0 or height <= 0:
            return
        factor = min(width / crop.width, height / crop.height, 5)
        crop = crop.resize(tuple(max(1, round(n * factor)) for n in crop.size), Image.Resampling.LANCZOS)
        self.photo = ImageTk.PhotoImage(crop, master=self.window)
        self.preview.configure(image=self.photo)

    def move(self, offset):
        index = self.selected_index()
        if index is not None and 0 <= index + offset < len(self.images):
            key = self.images[index].key
            self.images[index], self.images[index + offset] = self.images[index + offset], self.images[index]
            save_word_image_order(self.run, self.images)
            self.update_list(key)
        return "break"

    def reverse(self):
        index = self.selected_index()
        if index is not None:
            key = self.images[index].key
            self.images.reverse()
            save_word_image_order(self.run, self.images)
            self.update_list(key)

    def transform(self, operation):
        index = self.selected_index()
        if index is not None:
            self.images[index] = operation(self.images[index])
            save_word_image_order(self.run, self.images)
            self.show_selected()

    def rotate_by_angle(self):
        try:
            degrees = float(self.angle_entry.get())
            if not math.isfinite(degrees):
                raise ValueError
        except ValueError:
            self.status.configure(text="Enter a numeric angle in degrees.")
            return
        self.transform(lambda image: image.rotate(degrees))

    def export(self):
        destination = filedialog.askdirectory(parent=self.window, title="Choose export folder", mustexist=True)
        if not destination:
            return
        snapshot = tuple(self.images)
        self.exporting = True
        self.export_button.configure(state="disabled")
        self.status.configure(text=f"Exporting {len(snapshot)} PNGs…")

        def write():
            try:
                self.export_status.put(export_word_images(destination, snapshot))
            except (OSError, ValueError, subprocess.SubprocessError) as error:
                self.export_status.put(error)

        threading.Thread(target=write, daemon=True).start()
        self.window.after(100, self.poll_export)

    def poll_export(self):
        if self.export_status.empty():
            self.window.after(100, self.poll_export)
            return
        outcome = self.export_status.get()
        self.exporting = False
        self.export_button.configure(state="normal" if self.images else "disabled")
        if isinstance(outcome, Exception):
            self.status.configure(text="Export failed")
            messagebox.showerror("Could not export images", str(outcome), parent=self.window)
        else:
            self.status.configure(text=f"Export saved to {outcome}")
