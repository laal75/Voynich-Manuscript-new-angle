"""Reassemble saved word crops in their original page positions."""

import json
import tkinter as tk
from collections import Counter
from dataclasses import dataclass, replace
from functools import lru_cache
from tkinter import ttk

from PIL import Image, ImageOps, ImageTk

from box_comparison import NEW_BOX_COLOUR
from glyph_review import read_json
from transcribe_qwen4 import atomic_write, render_page
from transcribe_words import load_word_plan, saved_word_plans


LAYOUT_FILE = "word-page-layout.json"
TILES_FILE = "word-page-tiles.json"


def layout_word_boxes(size, lines, *, mirror=False, bottom_first=False, reverse_words=False):
    """Keep the original positions unless they would stack crops over one another."""
    width, height = size
    rows = []
    placed = []
    gap = 2
    for line in sorted(lines, key=lambda row: row["y"], reverse=bottom_first):
        boxes = line["boxes"]
        if not boxes:
            continue
        vertical_shift = height - max(box[3] for box in boxes) - min(box[1] for box in boxes) if bottom_first else 0
        row = []
        right_edge = 0
        for box in sorted(boxes, key=lambda crop: crop[0]):
            left, top, right, bottom = box
            x = right_edge + gap if left < right_edge else left
            right_edge = x + right - left
            row.append((box, (x, top + vertical_shift, right_edge, bottom + vertical_shift)))
        if reverse_words:
            axis = row[0][1][0] + row[-1][1][2]
            row = [(box, (axis - right, top, axis - left, bottom))
                   for box, (left, top, right, bottom) in row]
        shift = max((
            old_bottom + gap - top
            for _, (left, top, right, _) in row
            for old_left, _, old_right, old_bottom in placed
            if left < old_right and old_left < right and top < old_bottom
        ), default=0)
        row = [(box, (left, top + shift, right, bottom + shift))
               for box, (left, top, right, bottom) in row]
        rows.append(row)
        placed.extend(destination for _, destination in row)

    width = max(width, max((box[2] for box in placed), default=0))
    height = max(height, max((box[3] for box in placed), default=0))
    positions = []
    for row in rows:
        for source, (x0, y0, x1, y1) in row:
            if mirror:
                x0, x1 = width - x1, width - x0
            positions.append((source, (x0, y0, x1, y1)))
    return (width, height), positions


@dataclass(frozen=True)
class WordTile:
    key: str
    source: tuple
    x: int
    y: int
    flipped: bool

    @property
    def width(self):
        return self.source[2] - self.source[0]

    @property
    def height(self):
        return self.source[3] - self.source[1]

    @property
    def bounds(self):
        return self.x, self.y, self.x + self.width, self.y + self.height


def boxes_overlap(a, b):
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def arrangement_key(options):
    return "".join(str(int(options[key])) for key in ("mirror", "bottom_first", "reverse_words", "invert_page"))


def build_word_tiles(size, lines, options, edits):
    (width, height), positions = layout_word_boxes(
        size, lines, mirror=options["mirror"], bottom_first=options["bottom_first"],
        reverse_words=options["reverse_words"],
    )
    saved_positions = edits.get("positions", {}).get(arrangement_key(options), {})
    flips = edits.get("flips", {})
    occurrences = Counter()
    initial = []
    for source, (x, top, _, bottom) in positions:
        source = tuple(source)
        occurrences[source] += 1
        key = ":".join(map(str, (*source, occurrences[source])))
        y = height - bottom if options["invert_page"] else top
        initial.append(WordTile(key, source, x, y, flips.get(key, False)))

    # Keep dragged tiles fixed and move any new automatic placements clear of them.
    placed = {}
    for tile in initial:
        if tile.key in saved_positions:
            x, y = saved_positions[tile.key]
            moved = replace(tile, x=x, y=y)
            if not any(boxes_overlap(moved.bounds, other.bounds) for other in placed.values()):
                placed[tile.key] = moved
    for tile in initial:
        if tile.key in placed:
            continue
        while colliding := [other for other in placed.values() if boxes_overlap(tile.bounds, other.bounds)]:
            tile = replace(tile, y=max(other.bounds[3] for other in colliding) + 2)
        placed[tile.key] = tile
    width = max(width, max((tile.bounds[2] for tile in placed.values()), default=0))
    height = max(height, max((tile.bounds[3] for tile in placed.values()), default=0))
    return (width, height), {tile.key: placed[tile.key] for tile in initial}


class WordPageLayout:
    def __init__(self, parent, run, page_count, start_page=None, *, embedded=False, new_boxes=False):
        self.run = run
        self.page_count = page_count
        self.embedded = embedded
        self.settings_path = run / ("word-page-yellow-layout.json" if new_boxes else LAYOUT_FILE)
        self.tiles_path = run / ("word-page-yellow-tiles.json" if new_boxes else TILES_FILE)
        self.empty_message = "No new boxes or Ductus candidates" if new_boxes else "No saved word boxes"
        self.pages = {}
        self.render = lru_cache(maxsize=3)(render_page)
        self.tiles = {}
        self.layout_size = None
        self.tile_photos = {}
        self.table_photos = {}
        self.tile_items = {}
        self.tile_outlines = {}
        self.box_colours = {}
        self.selected = None
        self.tile_drag = None
        self.edits = {}
        self.page_number = None
        self.source_image = None
        self.crop_image = None
        self.lines = []
        self.paragraphs = []
        self.zoom = 1.0
        self.transform = None
        self.settings = read_json(self.settings_path)
        if embedded:
            self.window = parent
        else:
            self.window = tk.Toplevel(parent, background=parent.cget("background"))
            self.window.title("Word page layout")
            self.window.geometry("900x820")
            self.window.minsize(630, 450)
            self.window.bind("<Escape>", lambda event: self.window.destroy())

        header = ttk.Frame(self.window, padding=(10, 9))
        header.pack(fill="x")
        title_style = "Heading.TLabel" if embedded else "Title.TLabel"
        title = "New-box layout" if new_boxes else "Word page layout"
        ttk.Label(header, text=title, style=title_style).pack(side="left")
        self.flip_button = ttk.Button(header, text="Flip selected word", command=self.flip_selected, state="disabled")
        self.flip_button.pack(side="right")
        if not embedded:
            ttk.Button(header, text="Refresh", command=self.refresh).pack(side="right", padx=(0, 6))

        controls = ttk.Frame(self.window, padding=(10, 0, 10, 8))
        controls.pack(fill="x")
        page_nav = ttk.Frame(controls)
        page_nav.pack(fill="x", pady=(0, 5))
        if not embedded:
            ttk.Button(page_nav, text="‹", width=3, command=lambda: self.step(-1)).pack(side="left")
            ttk.Label(page_nav, text="PDF page").pack(side="left", padx=(8, 5))
            self.page_box = ttk.Combobox(page_nav, width=6, state="readonly")
            self.page_box.pack(side="left")
            self.page_box.bind("<<ComboboxSelected>>", lambda event: self.select_page())
            ttk.Button(page_nav, text="›", width=3, command=lambda: self.step(1)).pack(side="left", padx=(5, 0))
        ttk.Button(page_nav, text="Fit", command=self.fit).pack(side="right")
        self.zoom_label = ttk.Label(page_nav, width=6, anchor="center")
        self.zoom_label.pack(side="right")
        self.status = ttk.Label(page_nav, text=self.empty_message)
        self.status.pack(side="left", padx=(0 if embedded else 14, 0))

        orientation = ttk.Frame(controls)
        orientation.pack(fill="x")
        self.mirror = tk.BooleanVar(self.window)
        self.invert_page = tk.BooleanVar(self.window)
        self.direction = tk.StringVar(self.window, "down")
        self.reverse_words = tk.BooleanVar(self.window)
        self.invert_words = tk.BooleanVar(self.window)
        self.flip_words = tk.BooleanVar(self.window)
        ttk.Checkbutton(orientation, text="Reverse page", variable=self.mirror,
                        command=self.apply_controls).pack(side="left", padx=(0, 12))
        ttk.Checkbutton(orientation, text="Invert page", variable=self.invert_page,
                        command=self.apply_controls).pack(side="left")
        direction = ttk.Frame(controls)
        direction.pack(fill="x", pady=(5, 0))
        for value, label in (("down", "Top to bottom"), ("up", "Bottom to top")):
            ttk.Radiobutton(direction, text=label, value=value, variable=self.direction,
                             command=self.apply_controls).pack(side="left", padx=(0, 8))

        words = ttk.Frame(controls)
        words.pack(fill="x", pady=(5, 0))
        ttk.Checkbutton(words, text="Reverse words", variable=self.reverse_words,
                        command=self.apply_controls).pack(side="left", padx=(0, 12))
        ttk.Checkbutton(words, text="Invert words", variable=self.invert_words,
                        command=self.apply_controls).pack(side="left", padx=(0, 12))
        ttk.Checkbutton(words, text="Flip all words", variable=self.flip_words,
                        command=self.apply_controls).pack(side="left")

        listing = ttk.Frame(self.window, padding=(10, 0, 10, 10))
        listing.pack(side="bottom", fill="x")
        self.table = ttk.Treeview(listing, columns=("x", "y", "flip"), show="tree headings",
                                  height=4, selectmode="browse", style="Coverage.Treeview")
        self.table.heading("#0", text="Word image")
        self.table.column("#0", width=104, minwidth=84)
        for key, label in (("x", "X"), ("y", "Y"), ("flip", "Flipped")):
            self.table.heading(key, text=label)
            self.table.column(key, width=58, minwidth=40, anchor="center")
        scrollbar = ttk.Scrollbar(listing, orient="vertical", command=self.table.yview)
        scrollbar.pack(side="right", fill="y")
        self.table.configure(yscrollcommand=scrollbar.set)
        self.table.pack(fill="x")
        self.table.bind("<<TreeviewSelect>>", lambda event: self.select_tile())
        self.canvas = tk.Canvas(self.window, background="#25292b", highlightthickness=0, borderwidth=0)
        self.canvas.pack(fill="both", expand=True, padx=10, pady=(0, 10))
        self.canvas.bind("<Configure>", lambda event: self.draw())
        self.canvas.bind("<ButtonPress-1>", self.start_pan)
        self.canvas.bind("<B1-Motion>", self.drag)
        self.canvas.bind("<ButtonRelease-1>", self.end_drag)
        for sequence in ("<MouseWheel>", "<Button-4>", "<Button-5>"):
            self.canvas.bind(sequence, self.zoom_at_pointer)
        if not embedded:
            self.refresh(start_page)

    def refresh(self, start_page=None):
        current = start_page if start_page is not None else self.page_box.get()
        self.pages = {str(number): lines for number, _, lines in saved_word_plans(self.run, self.page_count)}
        self.page_box.configure(values=list(self.pages))
        if self.pages:
            self.page_box.set(str(current) if str(current) in self.pages else next(iter(self.pages)))
            self.select_page()
        else:
            self.page_box.set("")
            self.show_page(None, None, [])

    def step(self, offset):
        pages = list(self.pages)
        current = self.page_box.get()
        if current in self.pages:
            index = pages.index(current) + offset
            if 0 <= index < len(pages):
                self.page_box.set(pages[index])
                self.select_page()

    def select_page(self):
        number = self.page_box.get()
        self.follow_page(int(number), self.render(int(number)))

    def follow_page(self, number, image):
        _, plan = load_word_plan(self.run, number)
        colours = {tuple(box): NEW_BOX_COLOUR for box in plan.get("highlights", [])}
        self.show_page(number, image, plan.get("lines", []), plan.get("paragraphs", []), box_colours=colours)

    def show_page(self, number, image, lines, paragraphs=(), *, crop_image=None, box_colours=None):
        box_colours = box_colours or {}
        changed_page = number != self.page_number
        self.settings = read_json(self.settings_path)
        edits = read_json(self.tiles_path).get(str(number), {})
        recorded = self.settings.get(str(number), {})
        options = self.orientation_options()
        choice = {key: recorded.get(key, False) for key in options}
        if (not changed_page and image is self.source_image and crop_image is self.crop_image and lines == self.lines
                and paragraphs == self.paragraphs and choice == options and edits == self.edits
                and box_colours == self.box_colours):
            return
        self.page_number = number
        self.source_image = image
        self.crop_image = crop_image
        self.box_colours = box_colours
        self.lines = lines
        self.paragraphs = paragraphs
        self.edits = edits
        if changed_page:
            self.selected = None
            self.zoom = 1.0
            self.canvas.xview_moveto(0)
            self.canvas.yview_moveto(0)
        self.mirror.set(choice["mirror"])
        self.invert_page.set(choice["invert_page"])
        self.direction.set("up" if choice["bottom_first"] else "down")
        self.reverse_words.set(choice["reverse_words"])
        self.invert_words.set(choice["invert_words"])
        self.flip_words.set(choice["flip_words"])
        scope = f"Page {number} · " if self.embedded and number is not None else ""
        count = sum(len(line["boxes"]) for line in lines)
        count_label = f"{count} word boxes" if count else self.empty_message
        paragraph_label = f" · {len(paragraphs)} paragraphs" if paragraphs else ""
        self.status.configure(text=f"{scope}{count_label}{paragraph_label}")
        self.update_tiles()

    def apply_controls(self):
        if self.lines:
            number = str(self.page_number)
            self.settings = read_json(self.settings_path)
            self.settings[number] = self.orientation_options()
            atomic_write(self.settings_path, json.dumps(self.settings, indent=2) + "\n")
            self.update_tiles()

    def orientation_options(self):
        return {
            "mirror": self.mirror.get(), "bottom_first": self.direction.get() == "up",
            "reverse_words": self.reverse_words.get(), "invert_words": self.invert_words.get(),
            "flip_words": self.flip_words.get(),
            "invert_page": self.invert_page.get(),
        }

    def update_tiles(self):
        if self.lines:
            self.layout_size, self.tiles = build_word_tiles(
                self.source_image.size, self.lines, self.orientation_options(), self.edits,
            )
        else:
            self.layout_size, self.tiles = None, {}
        self.tile_drag = None
        self.table.delete(*self.table.get_children())
        self.table_photos.clear()
        for index, tile in enumerate(self.tiles.values(), start=1):
            preview = self.tile_image(tile)
            preview.thumbnail((36, 20), Image.Resampling.LANCZOS)
            self.table_photos[tile.key] = ImageTk.PhotoImage(preview, master=self.window)
            self.table.insert("", "end", iid=tile.key, text=str(index), image=self.table_photos[tile.key],
                              values=self.tile_table_values(tile))
        if self.selected in self.tiles:
            self.table.selection_set(self.selected)
            self.table.see(self.selected)
        else:
            self.selected = None
        self.flip_button.configure(state="normal" if self.selected else "disabled")
        self.draw()

    def word_is_flipped(self, tile):
        return self.flip_words.get() != tile.flipped

    def tile_table_values(self, tile):
        return tile.x, tile.y, "Yes" if self.word_is_flipped(tile) else "No"

    def tile_image(self, tile):
        if self.crop_image is None:
            crop = self.source_image.crop(tile.source)
        else:
            x0, y0, x1, y1 = tile.source
            sx = self.crop_image.width / self.source_image.width
            sy = self.crop_image.height / self.source_image.height
            crop = self.crop_image.crop((round(x0 * sx), round(y0 * sy), round(x1 * sx), round(y1 * sy)))
        if self.mirror.get() != self.word_is_flipped(tile):
            crop = ImageOps.mirror(crop)
        if self.invert_page.get() != self.invert_words.get():
            crop = ImageOps.flip(crop)
        return crop

    def draw(self):
        self.canvas.delete("all")
        self.tile_photos.clear()
        self.tile_items.clear()
        self.tile_outlines.clear()
        width, height = self.canvas.winfo_width(), self.canvas.winfo_height()
        if self.layout_size is None:
            self.transform = None
            self.zoom_label.configure(text="")
            return
        if min(width, height) < 40:
            return
        page_width, page_height = self.layout_size
        fit = min((width - 24) / page_width, (height - 24) / page_height)
        scale = fit * self.zoom
        target = max(1, round(page_width * scale)), max(1, round(page_height * scale))
        view_width, view_height = max(width, target[0] + 24), max(height, target[1] + 24)
        x, y = (view_width - target[0]) // 2, (view_height - target[1]) // 2
        self.canvas.create_rectangle(x, y, x + target[0], y + target[1], fill="#f5eddb", width=0)
        for paragraph in self.paragraphs:
            left, top, right, bottom = paragraph
            members = [
                tile.bounds for tile in self.tiles.values()
                if 2 * left <= tile.source[0] + tile.source[2] <= 2 * right
                and 2 * top <= tile.source[1] + tile.source[3] <= 2 * bottom
            ]
            if members:
                self.canvas.create_rectangle(
                    x + min(box[0] for box in members) * scale - 3,
                    y + min(box[1] for box in members) * scale - 3,
                    x + max(box[2] for box in members) * scale + 3,
                    y + max(box[3] for box in members) * scale + 3,
                    outline="#a37534", dash=(4, 3), tags=("paragraph-group",),
                )
        for tile in self.tiles.values():
            left, top = round(x + tile.x * scale), round(y + tile.y * scale)
            right = round(x + (tile.x + tile.width) * scale)
            bottom = round(y + (tile.y + tile.height) * scale)
            image = self.tile_image(tile).resize((max(1, right - left), max(1, bottom - top)),
                                                 Image.Resampling.BICUBIC)
            photo = ImageTk.PhotoImage(image, master=self.window)
            self.tile_photos[tile.key] = photo
            self.tile_items[tile.key] = self.canvas.create_image(left, top, image=photo, anchor="nw")
            colour = self.box_colours.get(tile.source)
            if colour:
                self.tile_outlines[tile.key] = self.canvas.create_rectangle(
                    left, top, right, bottom, outline=colour, width=2, tags=("tile-outline",),
                )
        self.canvas.configure(scrollregion=(0, 0, view_width, view_height))
        self.transform = x, y, scale, view_width, view_height
        self.zoom_label.configure(text=f"{self.zoom:.0%}")
        self.highlight_selected()

    def select_tile(self):
        selected = self.table.selection()
        self.selected = selected[0] if selected else None
        self.flip_button.configure(state="normal" if self.selected else "disabled")
        self.highlight_selected()

    def highlight_selected(self, collision=False):
        self.canvas.delete("selected-tile")
        item = self.tile_items.get(self.selected)
        if item is not None:
            bounds = self.canvas.bbox(item)
            if self.selected in self.tile_outlines:
                left, top, right, bottom = bounds
                bounds = (left - 2, top - 2, right + 2, bottom + 2)
            self.canvas.create_rectangle(*bounds, outline="#de745d" if collision else "#71bba2",
                                         width=2, tags=("selected-tile",))

    def save_tile(self, tile, *, position=False, flip=False):
        path = self.tiles_path
        document = read_json(path)
        edits = document.setdefault(str(self.page_number), {})
        if position:
            variant = arrangement_key(self.orientation_options())
            edits.setdefault("positions", {}).setdefault(variant, {})[tile.key] = [tile.x, tile.y]
        if flip:
            edits.setdefault("flips", {})[tile.key] = tile.flipped
        atomic_write(path, json.dumps(document, indent=2) + "\n")
        self.edits = edits
        self.tiles[tile.key] = tile

    def flip_selected(self):
        tile = self.tiles.get(self.selected)
        if tile is not None:
            self.save_tile(replace(tile, flipped=not tile.flipped), flip=True)
            self.update_tiles()

    def fit(self):
        self.zoom = 1.0
        self.draw()
        self.canvas.xview_moveto(0)
        self.canvas.yview_moveto(0)

    def start_pan(self, event):
        if self.transform is not None:
            x, y, scale, _, _ = self.transform
            pointer = self.canvas.canvasx(event.x), self.canvas.canvasy(event.y)
            source_x, source_y = (pointer[0] - x) / scale, (pointer[1] - y) / scale
            for tile in self.tiles.values():
                if tile.x <= source_x < tile.x + tile.width and tile.y <= source_y < tile.y + tile.height:
                    self.selected = tile.key
                    self.table.selection_set(tile.key)
                    self.table.focus(tile.key)
                    self.table.see(tile.key)
                    self.select_tile()
                    self.tile_drag = tile, pointer
                    self.canvas.configure(cursor="hand2")
                    return
            self.canvas.scan_mark(event.x, event.y)
            self.canvas.configure(cursor="fleur")

    def drag(self, event):
        if self.tile_drag:
            tile = self.dragged_tile(event)
            x, y, scale, _, _ = self.transform
            item = self.tile_items[tile.key]
            self.canvas.coords(item, round(x + tile.x * scale), round(y + tile.y * scale))
            outline = self.tile_outlines.get(tile.key)
            if outline is not None:
                self.canvas.coords(outline, *self.canvas.bbox(item))
            self.highlight_selected(self.tile_collides(tile))
        elif self.transform is not None:
            self.canvas.scan_dragto(event.x, event.y, gain=1)

    def dragged_tile(self, event):
        tile, (start_x, start_y) = self.tile_drag
        _, _, scale, _, _ = self.transform
        width, height = self.layout_size
        x = tile.x + round((self.canvas.canvasx(event.x) - start_x) / scale)
        y = tile.y + round((self.canvas.canvasy(event.y) - start_y) / scale)
        return replace(tile, x=min(width - tile.width, max(0, x)), y=min(height - tile.height, max(0, y)))

    def tile_collides(self, tile):
        return any(tile.key != other.key and boxes_overlap(tile.bounds, other.bounds)
                   for other in self.tiles.values())

    def end_drag(self, event):
        self.canvas.configure(cursor="")
        if self.tile_drag is None:
            return
        original, _ = self.tile_drag
        tile = self.dragged_tile(event)
        self.tile_drag = None
        if tile != original:
            if self.tile_collides(tile):
                self.status.configure(text="Move rejected because word images overlap.")
            else:
                self.save_tile(tile, position=True)
                self.table.item(tile.key, values=self.tile_table_values(tile))
                scope = f"Page {self.page_number} · " if self.embedded else ""
                self.status.configure(text=f"{scope}{len(self.tiles)} word boxes")
        self.draw()

    def zoom_at_pointer(self, event):
        if self.transform is None or self.tile_drag:
            return "break"
        up = getattr(event, "num", 0) == 4 or getattr(event, "delta", 0) > 0
        zoom = min(7.0, max(1.0, self.zoom * (1.25 if up else 0.8)))
        if zoom == self.zoom:
            return "break"
        x, y, scale, _, _ = self.transform
        source_x = (self.canvas.canvasx(event.x) - x) / scale
        source_y = (self.canvas.canvasy(event.y) - y) / scale
        self.zoom = zoom
        self.draw()
        new_x, new_y, scale, width, height = self.transform
        self.canvas.xview_moveto((new_x + source_x * scale - event.x) / width)
        self.canvas.yview_moveto((new_y + source_y * scale - event.y) / height)
        return "break"
