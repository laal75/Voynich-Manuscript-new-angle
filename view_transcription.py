#!/usr/bin/env python3
"""View the local Voynich PDF beside its numbered Qwen4 transcription."""

import argparse
import json
import queue
import re
import subprocess
import sys
import threading
import tkinter as tk
from contextlib import suppress
from dataclasses import dataclass, field
from pathlib import Path
from statistics import median
from tkinter import messagebox, ttk

from PIL import Image, ImageDraw, ImageFont, ImageOps, ImageTk

from box_comparison import (
    PAGE as COMPARISON_PAGE, REGISTRATION, DUCTUS_CANDIDATE_COLOUR, NEW_BOX_COLOUR,
    BoxComparison, additional_boxes,
)
from coverage_view import CoverageView, collect_coverage, count_lines, PageCoverage
from glyph_review import apply_corrections, glyph_override, merge_ids, read_json, save_correction, source_key
from manuscript_scans import display_scan, ductus_word_boxes
from transcribe_qwen4 import PDF, ROOT, atomic_write, font_references, render_page
from transcribe_words import (
    PAGE_REGIONS, box_page_words, include_tall_strokes, load_word_plan, plan_words, save_word_plan,
)
from word_images import WordImageGallery
from word_page_layout import WordPageLayout


OUTPUT = ROOT / "qwen4_transcription"
DEFAULT_RUN = OUTPUT / "VoynichV101ThirdBox"
PILOT_DIR = OUTPUT / "v101-pilot"
PILOT_FILE = "page-003-bottom-line.json"
V101_FONT = ROOT / "VoynichV101ThirdBox.ttf"
SESSION_FILE = "viewer-session.json"

BG = "#111416"
PANEL = "#191d20"
VIEWPORT = "#25292b"
CONTROL = "#2a3033"
BORDER = "#3a4143"
TEXT = "#f0eee6"
MUTED = "#afb7b7"
AMBER = "#ebc47f"
CORRECTED = "#93dac0"
SANS = "DejaVu Sans"
MONO = "DejaVu Sans Mono"


@dataclass
class PageOutput:
    label: str
    lines: list = field(default_factory=list)
    source: str = ""
    registry: dict = field(default_factory=dict)
    registries: tuple = ()
    font: str = ""
    crop: list | None = None
    review_crops: list = field(default_factory=list)
    alternate: str = ""
    word_sites: dict = field(default_factory=dict)
    word_progress: tuple = ()


def read_outputs(run):
    state = read_json(run / "transcription.json")
    pilot_dir = PILOT_DIR if run == DEFAULT_RUN else run
    pilot = read_json(pilot_dir / PILOT_FILE)
    return state, pilot


def get_output(run, page_number, prefer_alternate=False):
    state, pilot = read_outputs(run)
    registry = state.get("registry", {})
    pilot_registry = pilot.get("registry", {})
    registries = (pilot_registry, registry)
    key = str(page_number)
    page = state.get("pages", {}).get(key)
    draft = state.get("drafts", {}).get(key)
    has_pilot = pilot.get("pdf_page") == page_number
    if has_pilot and (page is None or prefer_alternate):
        return PageOutput(
            "V101 pilot · Lowest handwritten line", [pilot["glyphs"]],
            source_key("pilot", page_number, pilot), pilot_registry, registries,
            font="v101" if V101_FONT.is_file() else "", crop=pilot["source_crop_pixels"],
            alternate="Show full page" if page is not None else "",
        )
    showing_draft = draft is not None and (page is None or prefer_alternate)
    entries = draft if showing_draft else page
    if entries is not None:
        settings = state.get("settings", {})
        if settings.get("font_sha256"):
            reference = read_json(run / "font-reference.json")
            font = "v101" if V101_FONT.is_file() and reference == font_references(V101_FONT) else ""
        else:
            font = "currier"
        if showing_draft:
            label = "Review draft · Qwen4 estimated these positions"
            kind = "draft"
            alternate = "Show full page" if page is not None else ""
        else:
            label = "Transcribed page"
            kind = "transcription"
            alternate = "Show pilot line" if has_pilot else "Show review draft" if draft is not None else ""
        return PageOutput(
            label, [line["glyphs"] for line in entries],
            source_key(kind, page_number, [settings, entries]), registry, registries,
            font=font, review_crops=[line.get("review_crop") for line in entries], alternate=alternate,
        )
    if key in state.get("failures", {}):
        return PageOutput(f"Analysis needs review · {state['failures'][key][:100]}")
    return PageOutput("No numbered output for this page")


def get_word_output(run, page_number, word_lines):
    output, plan = load_word_plan(run, page_number)
    if output is None or plan.get("lines") != word_lines:
        return PageOutput("Draw word boxes or select a text area to begin.", font="v101")
    saved = read_json(output / "words.json")
    words = saved.get("words", {})
    registry = {reference: {"id": number} for reference, number in saved.get("ids", {}).items()}
    lines, sites = [], {}
    for row, line in enumerate(word_lines, start=1):
        glyphs = []
        for index, box in enumerate(line["boxes"], start=1):
            entry = words.get(f"{row}-{index}", {})
            word = entry.get("glyphs", [])
            if not word:
                continue
            if glyphs:
                glyphs.append("|")
            source = source_key("word", page_number, box)
            for position, glyph in enumerate(word):
                sites[len(lines), len(glyphs)] = (source, position, box)
                glyphs.append(glyph)
        if glyphs:
            lines.append(glyphs)
    total = sum(len(line["boxes"]) for line in word_lines)
    rejected = sum("error" in entry for entry in words.values())
    label = f"Word crops · {len(words)}/{total} analysed"
    if rejected:
        label += f" · {rejected} need review"
    return PageOutput(
        label, lines, source_key("word-view", page_number, word_lines), registry, (registry,),
        font="v101", word_sites=sites, word_progress=(page_number, len(words), total),
    )


def glyph_images(font, registry, run, *, only=None, background=CONTROL):
    if font == "v101":
        typeface = ImageFont.truetype(str(V101_FONT), size=64)
        for reference, key in font_references(V101_FONT).items():
            if only is not None and reference not in only:
                continue
            left, top, right, bottom = typeface.getbbox(key)
            shape = Image.new("RGB", (right - left, bottom - top), background)
            ImageDraw.Draw(shape).text((-left, -top), key, font=typeface, fill=TEXT)
            shape.thumbnail((72, 58), Image.Resampling.LANCZOS)
            canvas = Image.new("RGB", (78, 64), background)
            canvas.paste(shape, ((78 - shape.width) // 2, (64 - shape.height) // 2))
            yield reference, canvas
    elif font == "currier":
        for index in range(1, 39):
            reference = f"C{index}"
            if only is not None and reference not in only:
                continue
            with Image.open(ROOT / "Letters" / "Currier" / f"{index}.gif") as glyph:
                yield reference, glyph.convert("RGB").resize((78, 54), Image.Resampling.BICUBIC)
    for reference, entry in registry.items():
        if entry.get("crop") and (only is None or reference in only):
            try:
                with Image.open(run / entry["crop"]) as image:
                    crop = image.convert("RGB")
            except FileNotFoundError:
                continue
            crop.thumbnail((78, 64), Image.Resampling.LANCZOS)
            yield reference, crop


class GlyphPicker:
    def __init__(self, parent, line, position, glyphs, ids, original, current, preview, choose):
        self.window = tk.Toplevel(parent, background=BG)
        self.window.title("Choose a glyph")
        self.window.transient(parent)
        self.window.geometry(f"{min(960, parent.winfo_screenwidth() - 70)}x"
                             f"{min(810, parent.winfo_screenheight() - 90)}")
        self.window.minsize(630, 400)
        self.window.bind("<Escape>", lambda event: self.window.destroy())
        self.images = []
        self.buttons = {}

        head = ttk.Frame(self.window, padding=(16, 12))
        head.pack(fill="x")
        heading = ttk.Frame(head)
        heading.pack(side="left", anchor="w")
        ttk.Label(heading, text="Choose a glyph", style="Title.TLabel").pack(anchor="w")
        ttk.Label(heading, text=f"Line {line + 1} · Glyph {position} from the right").pack(anchor="w")
        if preview is not None:
            preview.thumbnail((290, 76), Image.Resampling.LANCZOS)
            self.images.append(ImageTk.PhotoImage(preview, master=self.window))
            ttk.Label(head, image=self.images[-1]).pack(side="right")

        actions = ttk.Frame(self.window, padding=(16, 10))
        actions.pack(side="bottom", fill="x")
        ttk.Button(actions, text="Cancel", command=self.window.destroy).pack(side="right")

        def finish(reference):
            if choose(reference):
                self.window.destroy()

        if current != original:
            label = "Restore ?" if original == "?" else "Restore original"
            ttk.Button(actions, text=label, command=lambda: finish(None)).pack(side="left")
        if current != "?" and original != "?":
            ttk.Button(actions, text="Mark unknown", command=lambda: finish("?")).pack(side="left", padx=(6, 0))

        area = ttk.Frame(self.window, padding=(12, 0, 12, 0))
        area.pack(fill="both", expand=True)
        canvas = tk.Canvas(area, background=BG, highlightthickness=0)
        scroll = ttk.Scrollbar(area, orient="vertical", command=canvas.yview)
        canvas.configure(yscrollcommand=scroll.set)
        scroll.pack(side="right", fill="y")
        canvas.pack(side="left", fill="both", expand=True)
        grid = ttk.Frame(canvas)
        grid_item = canvas.create_window((0, 0), window=grid, anchor="nw")
        grid.bind("<Configure>", lambda event: canvas.configure(scrollregion=canvas.bbox("all")))
        for reference, image in glyphs:
            self.images.append(ImageTk.PhotoImage(image, master=self.window))
            label = f"{reference}  ·  ID {ids[reference]}" if reference in ids else reference
            button = ttk.Button(grid, text=label, image=self.images[-1], compound="top",
                                style="Selected.Glyph.TButton" if reference == current else "Glyph.TButton",
                                command=lambda value=reference: finish(value))
            self.buttons[reference] = button
        columns = 0

        def resize_grid(event):
            nonlocal columns
            canvas.itemconfigure(grid_item, width=event.width)
            new_columns = max(1, min(8, event.width // 104))
            if new_columns != columns:
                columns = new_columns
                for column in range(8):
                    grid.columnconfigure(column, weight=int(column < columns), uniform="glyphs")
                for index, button in enumerate(self.buttons.values()):
                    row, column = divmod(index, columns)
                    button.grid(row=row, column=column, sticky="nsew", padx=3, pady=3)

        canvas.bind("<Configure>", resize_grid)

        def scroll_grid(event):
            up = getattr(event, "num", 0) == 4 or getattr(event, "delta", 0) > 0
            canvas.yview_scroll(-2 if up else 2, "units")
            return "break"

        for sequence in ("<MouseWheel>", "<Button-4>", "<Button-5>"):
            self.window.bind(sequence, scroll_grid)
        self.window.grab_set()
        self.window.focus_set()


class Viewer:
    def __init__(self, root, run, start=None):
        self.root = root
        self.run = run
        try:
            session = read_json(run / SESSION_FILE)
        except (OSError, ValueError):
            session = {}
        self.page_number = 0
        self.page_image = None
        self.scan_image = None
        self.photo = None
        self.image_transform = None
        self.crop = None
        self.redraw_job = None
        self.restore_job = None
        self.zoom = 1.0
        self.text_value = ""
        self.glyph_mode = tk.StringVar(root, "ids")
        self.read_upwards = tk.BooleanVar(root, True)
        self.glyph_photos = {}
        self.page_output = PageOutput("")
        self.ids = {}
        self.corrections = {}
        self.edit_tags = {}
        self.review = {}
        self.prefer_alternate = False
        self.coverage_view = None
        self.word_image_gallery = None
        self.box_comparison = None
        self.analysis_process = None
        self.analysis_poll_job = None
        self.analysis_events = queue.SimpleQueue()
        self.stopping_analysis = False
        self.word_job = False
        self.active_word_progress = None
        self.word_mode = False
        self.word_lines = []
        self.highlighted_boxes = set()
        self.reference_boxes = None
        self.show_reference_boxes = tk.BooleanVar(root, session.get("ductus_candidates", True))
        self.selected_box = None
        self.paragraphs = []
        self.selected_paragraph = None
        self.box_edit = None
        self.box_start = None
        self.box_resize = None
        self.drag_origin = None
        info = subprocess.check_output(["pdfinfo", str(PDF)], text=True)
        self.page_count = next(int(line.split(":", 1)[1]) for line in info.splitlines()
                               if line.startswith("Pages:"))
        if start is None:
            start = session.get("page", 3)
            if not isinstance(start, int) or not 1 <= start <= self.page_count:
                start = min(3, self.page_count)
        if not 1 <= start <= self.page_count:
            raise ValueError(f"--page must be between 1 and {self.page_count}")
        root.title("Voynich Transcription")
        root.configure(background=BG)
        geometry = session.get("geometry", "")
        if isinstance(geometry, str) and re.fullmatch(r"\d+x\d+[+-]\d+[+-]\d+", geometry):
            root.geometry(geometry)
        else:
            root.geometry("1220x820")
        root.minsize(830, 530)
        self.configure_styles()
        self.build_interface()
        root.bind("<Control-Left>", lambda event: self.turn_page(-1))
        root.bind("<Control-Right>", lambda event: self.turn_page(1))
        root.bind("<Control-r>", lambda event: self.refresh())
        root.protocol("WM_DELETE_WINDOW", self.close)
        mode = session.get("glyph_mode")
        if mode in {"ids", "shapes", "mirrored"}:
            self.glyph_mode.set(mode)
        self.read_upwards.set(session.get("read_upwards", True))
        self.open_page(start)
        if session.get("word_mode"):
            self.toggle_word_mode()
        if session.get("panel") in self.page_layouts:
            self.right_views.select(self.page_layouts[session["panel"]].window)
        if session and session.get("page") == start:
            self.prefer_alternate = bool(session.get("alternate", False))
            self.refresh()
            self.restore_job = root.after(30, self.restore_session_view, session)

    def configure_styles(self):
        style = ttk.Style(self.root)
        style.theme_use("clam")
        style.configure(".", font=(SANS, 10), background=BG, foreground=TEXT)
        style.configure("Panel.TFrame", background=PANEL)
        style.configure("Title.TLabel", font=(SANS, 18, "bold"))
        style.configure("Panel.TLabel", background=PANEL)
        style.configure("Heading.TLabel", background=PANEL, font=(SANS, 12, "bold"))
        style.configure("Status.TLabel", background=PANEL, foreground=MUTED, font=(SANS, 10))
        style.configure("TButton", background=CONTROL, bordercolor=BORDER,
                        lightcolor=CONTROL, darkcolor=CONTROL, padding=(9, 6))
        style.map("TButton", background=[("active", BORDER)], foreground=[("disabled", MUTED)])
        style.configure("Glyph.TButton", padding=(4, 5))
        style.configure("Selected.Glyph.TButton", background=BORDER, foreground=CORRECTED)
        style.configure("View.TRadiobutton", background=PANEL, padding=(4, 3))
        style.map("View.TRadiobutton", background=[("disabled", PANEL)],
                  foreground=[("disabled", MUTED)], indicatorcolor=[("disabled", BORDER)])
        style.configure("View.TCheckbutton", background=PANEL, padding=(4, 3))
        style.configure("TEntry", fieldbackground=CONTROL, foreground=TEXT,
                        bordercolor=BORDER, insertcolor=TEXT, padding=(5, 5))
        style.configure("TScrollbar", background=CONTROL, troughcolor=PANEL,
                        bordercolor=PANEL, lightcolor=CONTROL, darkcolor=CONTROL,
                        arrowcolor=MUTED, gripcount=0)
        style.configure("Coverage.Treeview", background=PANEL, fieldbackground=PANEL,
                        foreground=TEXT, rowheight=27, bordercolor=BORDER)
        style.configure("Coverage.Treeview.Heading", background=CONTROL, foreground=TEXT,
                        padding=(4, 5))
        style.map("Coverage.Treeview", background=[("selected", BORDER)],
                  foreground=[("selected", TEXT)])
        style.configure("Coverage.Horizontal.TProgressbar", background=CORRECTED,
                        troughcolor=CONTROL, bordercolor=CONTROL,
                        lightcolor=CORRECTED, darkcolor=CORRECTED)
        style.configure("Viewer.TNotebook", background=BG, borderwidth=0)
        style.configure("Viewer.TNotebook.Tab", background=CONTROL, foreground=MUTED, padding=(12, 6))
        style.map("Viewer.TNotebook.Tab", background=[("selected", PANEL)], foreground=[("selected", TEXT)])

    def build_interface(self):
        toolbar = ttk.Frame(self.root, padding=(18, 12))
        toolbar.pack(fill="x")
        ttk.Label(toolbar, text="Voynich Transcription", style="Title.TLabel").pack(side="left")
        navigation = ttk.Frame(toolbar)
        navigation.pack(side="right")

        self.prev_button = ttk.Button(navigation, text="‹", width=3,
                                      command=lambda: self.turn_page(-1))
        self.prev_button.pack(side="left", padx=(0, 8))
        ttk.Label(navigation, text="PDF page").pack(side="left", padx=(0, 7))
        self.page_entry = ttk.Entry(navigation, width=5, justify="center")
        self.page_entry.pack(side="left")
        self.page_entry.bind("<Return>", self.submit_page)
        ttk.Label(navigation, text=f"of {self.page_count}").pack(side="left", padx=(7, 8))
        self.next_button = ttk.Button(navigation, text="›", width=3,
                                      command=lambda: self.turn_page(1))
        self.next_button.pack(side="left")
        self.coverage_button = ttk.Button(navigation, text="Coverage", command=self.show_coverage)
        self.coverage_button.pack(side="left", padx=(14, 0))
        ttk.Button(navigation, text="Word images", command=self.show_word_images).pack(side="left", padx=(6, 0))

        analysis = ttk.Frame(self.root, padding=(18, 0, 18, 10))
        analysis.pack(fill="x")
        self.analyse_page_button = ttk.Button(
            analysis, text="Analyse page", command=lambda: self.start_analysis(self.page_number)
        )
        self.analyse_page_button.pack(side="left")
        self.analyse_range_button = ttk.Button(
            analysis, text="Analyse from here", command=lambda: self.start_analysis(self.page_count)
        )
        self.analyse_range_button.pack(side="left", padx=(6, 0))
        self.analyse_all_words_button = ttk.Button(
            analysis, text="Analyse all word boxes", command=self.start_all_word_analysis
        )
        self.analyse_all_words_button.pack(side="left", padx=(6, 0))
        self.stop_button = ttk.Button(analysis, text="Stop", command=self.stop_analysis, state="disabled")
        self.stop_button.pack(side="left", padx=(6, 0))
        ttk.Button(analysis, text="Restart viewer", command=self.restart_viewer).pack(side="right")
        self.analysis_status = ttk.Label(analysis, anchor="w", wraplength=480)
        self.analysis_status.pack(side="left", fill="x", expand=True, padx=(14, 0))

        self.word_progress_row = ttk.Frame(self.root, padding=(18, 0, 18, 8))
        self.word_progress_label = ttk.Label(self.word_progress_row, width=43)
        self.word_progress_label.pack(side="left")
        self.word_progress_bar = ttk.Progressbar(
            self.word_progress_row, mode="determinate", style="Coverage.Horizontal.TProgressbar"
        )
        self.word_progress_bar.pack(side="left", fill="x", expand=True, padx=(8, 0))

        split = ttk.Panedwindow(self.root, orient="horizontal")
        self.main_split = split
        split.pack(fill="both", expand=True, padx=16, pady=(0, 16))
        scan = ttk.Frame(split, style="Panel.TFrame")
        self.right_views = ttk.Notebook(split, style="Viewer.TNotebook")
        split.add(scan, weight=3)
        split.add(self.right_views, weight=2)
        output = ttk.Frame(self.right_views, style="Panel.TFrame")
        self.layout_tab = ttk.Frame(self.right_views, style="Panel.TFrame")
        new_boxes_tab = ttk.Frame(self.right_views, style="Panel.TFrame")
        self.right_views.add(output, text="Transcription")
        self.right_views.add(self.layout_tab, text="Scanned words")
        self.right_views.add(new_boxes_tab, text="New boxes")
        self.build_scan_panel(scan)
        self.build_output_panel(output)
        self.embedded_layout = WordPageLayout(self.layout_tab, self.run, self.page_count, embedded=True)
        self.new_box_view = WordPageLayout(new_boxes_tab, self.run, self.page_count, embedded=True, new_boxes=True)
        self.page_layouts = {"layout": self.embedded_layout, "yellow": self.new_box_view}
        self.right_views.bind("<<NotebookTabChanged>>", lambda event: self.sync_page_layout())

    def build_scan_panel(self, panel):
        head = ttk.Frame(panel, style="Panel.TFrame", padding=(14, 9))
        head.pack(fill="x")
        self.scan_heading = ttk.Label(head, text="Manuscript", style="Heading.TLabel")
        self.scan_heading.pack(side="left")
        self.zoom_label = ttk.Label(head, style="Status.TLabel", width=6, anchor="center")
        for label, command in (
            ("+", lambda: self.adjust_zoom(1.25)),
            ("Fit", self.fit_page),
            ("−", lambda: self.adjust_zoom(0.8)),
        ):
            ttk.Button(head, text=label, width=3, command=command).pack(side="right", padx=(5, 0))
        self.zoom_label.pack(side="right")
        self.word_mode_button = ttk.Button(head, text="Word boxes", command=self.toggle_word_mode)
        self.word_mode_button.pack(side="left", padx=(10, 0))
        self.compare_boxes_button = ttk.Button(head, text="Compare boxes", command=self.show_box_comparison)

        self.word_controls = ttk.Frame(panel, style="Panel.TFrame", padding=(14, 0, 14, 8))
        proposals = ttk.Frame(self.word_controls, style="Panel.TFrame")
        proposals.pack(fill="x", pady=(0, 5))
        actions = ttk.Frame(self.word_controls, style="Panel.TFrame")
        actions.pack(fill="x")
        self.box_page_button = ttk.Button(proposals, text="Box all words", command=self.box_current_page)
        self.box_page_button.pack(side="left")
        self.area_button = ttk.Button(proposals, text="Box a text area",
                                     command=lambda: self.begin_box_edit("area"))
        self.area_button.pack(side="left", padx=(5, 0))
        self.paragraph_button = ttk.Button(
            proposals, text="Draw paragraph", command=lambda: self.begin_box_edit("paragraph")
        )
        self.paragraph_button.pack(side="left", padx=(5, 0))
        self.draw_box_button = ttk.Button(actions, text="Draw box", command=self.begin_word_box)
        self.draw_box_button.pack(side="left")
        self.delete_box_button = ttk.Button(actions, text="Delete box", command=self.delete_word_box)
        self.delete_box_button.pack(side="left", padx=(5, 0))
        self.tall_box_button = ttk.Button(proposals, text="Tall glyphs", command=self.extend_tall_boxes)
        self.tall_box_button.pack(side="left", padx=(5, 0))
        self.read_words_button = ttk.Button(actions, text="Read words", command=self.start_word_analysis)
        self.read_words_button.pack(side="left", padx=(5, 0))
        self.stop_words_button = ttk.Button(
            actions, text="Stop reading", command=self.stop_analysis, state="disabled"
        )
        self.stop_words_button.pack(side="left", padx=(5, 0))
        self.reference_button = ttk.Checkbutton(
            actions, text="Ductus candidates", variable=self.show_reference_boxes,
            command=self.draw_word_boxes, style="View.TCheckbutton",
        )

        area = ttk.Frame(panel, style="Panel.TFrame")
        self.scan_area = area
        area.pack(fill="both", expand=True)
        area.rowconfigure(0, weight=1)
        area.columnconfigure(0, weight=1)
        self.canvas = tk.Canvas(area, background=VIEWPORT, highlightthickness=0, width=660)
        self.canvas.grid(row=0, column=0, sticky="nsew")
        vertical = ttk.Scrollbar(area, orient="vertical", command=self.canvas.yview)
        horizontal = ttk.Scrollbar(area, orient="horizontal", command=self.canvas.xview)
        vertical.grid(row=0, column=1, sticky="ns")
        horizontal.grid(row=1, column=0, sticky="ew")
        self.canvas.configure(yscrollcommand=vertical.set, xscrollcommand=horizontal.set)
        self.canvas.bind("<Configure>", self.schedule_redraw)
        self.canvas.bind("<MouseWheel>", self.zoom_at_pointer)
        self.canvas.bind("<Button-4>", self.zoom_at_pointer)
        self.canvas.bind("<Button-5>", self.zoom_at_pointer)
        self.canvas.bind("<ButtonPress-1>", self.start_pan)
        self.canvas.bind("<B1-Motion>", self.drag_page)
        self.canvas.bind("<ButtonRelease-1>", self.end_pan)
        self.canvas.bind("<Motion>", self.hover_box_edge)
        self.canvas.bind("<Escape>", lambda event: self.cancel_box_edit())
        self.canvas.bind("<Delete>", self.delete_word_box)
        self.canvas.bind("<Return>", self.draw_box_shortcut)
        self.canvas.bind("<KP_Enter>", self.draw_box_shortcut)

    def build_output_panel(self, panel):
        head = ttk.Frame(panel, style="Panel.TFrame", padding=(14, 9))
        head.pack(fill="x")
        ttk.Label(head, text="Transcription", style="Heading.TLabel").pack(side="left")
        self.copy_button = ttk.Button(head, text="Copy", command=self.copy_output)
        self.copy_button.pack(side="right")
        ttk.Button(head, text="Refresh", command=self.refresh).pack(side="right", padx=(0, 6))

        detail = ttk.Frame(panel, style="Panel.TFrame", padding=(14, 0, 14, 10))
        detail.pack(fill="x")
        controls = ttk.Frame(detail, style="Panel.TFrame")
        controls.pack(fill="x", pady=(0, 7))
        self.shape_buttons = []
        for value, label in (("ids", "IDs"), ("shapes", "Glyphs"), ("mirrored", "Mirrored")):
            button = ttk.Radiobutton(controls, text=label, value=value, variable=self.glyph_mode,
                                     style="View.TRadiobutton", command=self.change_glyph_mode)
            button.pack(side="left")
            if value != "ids":
                self.shape_buttons.append(button)
        ttk.Checkbutton(controls, text="Read upwards", variable=self.read_upwards,
                        style="View.TCheckbutton", command=self.change_reading_direction).pack(side="left")
        self.status = ttk.Label(detail, style="Status.TLabel")
        self.status.pack(anchor="w")
        self.coverage_summary = ttk.Label(detail, style="Status.TLabel")
        self.coverage_summary.pack(anchor="w")
        self.crop_button = ttk.Button(detail, text="Zoom to source line", command=self.focus_crop)
        self.source_button = ttk.Button(detail, command=self.toggle_output_source)

        self.legend = ttk.Label(panel, text="",
                                style="Status.TLabel", padding=(14, 10))
        self.legend.pack(fill="x", side="bottom")
        body = ttk.Frame(panel, style="Panel.TFrame")
        body.pack(fill="both", expand=True, padx=(14, 7))
        body.rowconfigure(0, weight=1)
        body.columnconfigure(0, weight=1)
        scrollbar = ttk.Scrollbar(body, orient="vertical")
        horizontal = ttk.Scrollbar(body, orient="horizontal")
        scrollbar.grid(row=0, column=1, sticky="ns")
        horizontal.grid(row=1, column=0, sticky="ew")
        self.output = tk.Text(body, width=37, wrap="none", borderwidth=0, relief="flat",
                              highlightthickness=0, background=PANEL, foreground=TEXT,
                              selectbackground="#485359", selectforeground=TEXT,
                              font=(MONO, 14), padx=0, pady=3, spacing3=9,
                              yscrollcommand=scrollbar.set, xscrollcommand=horizontal.set)
        self.output.grid(row=0, column=0, sticky="nsew")
        scrollbar.configure(command=self.output.yview)
        horizontal.configure(command=self.output.xview)
        self.output.tag_configure("uncertain", foreground=AMBER)
        self.output.tag_configure("marked-unknown", underline=True)
        self.output.tag_configure("corrected", foreground=CORRECTED, underline=True)
        self.output.tag_configure("empty", foreground=MUTED, font=(SANS, 11))

    def submit_page(self, _event):
        try:
            target = int(self.page_entry.get().strip())
            if not 1 <= target <= self.page_count:
                raise ValueError
        except ValueError:
            self.root.bell()
            self.set_page_entry()
            return "break"
        self.open_page(target)
        return "break"

    def set_page_entry(self):
        self.page_entry.delete(0, "end")
        self.page_entry.insert(0, str(self.page_number))

    def turn_page(self, direction):
        target = self.page_number + direction
        if 1 <= target <= self.page_count:
            self.open_page(target)

    def open_page(self, page_number):
        self.page_image = render_page(page_number)
        self.scan_image = display_scan(page_number, self.page_image)
        self.scan_heading.configure(text="Manuscript · Ductus" if self.scan_image is not self.page_image
                                    else "Manuscript · PDF")
        self.image_transform = None
        self.prefer_alternate = False
        self.page_number = page_number
        self.reference_boxes = None
        if page_number == COMPARISON_PAGE and REGISTRATION.is_file():
            self.compare_boxes_button.pack(side="left", padx=(6, 0))
        else:
            self.compare_boxes_button.pack_forget()
        self.selected_box = None
        self.selected_paragraph = None
        self.cancel_box_edit()
        if self.word_mode:
            self.load_current_word_boxes()
        self.set_page_entry()
        self.prev_button.configure(state="normal" if page_number > 1 else "disabled")
        self.next_button.configure(state="normal" if page_number < self.page_count else "disabled")
        self.zoom = 1.0
        self.refresh()
        self.scroll_to_reading_start()

    def refresh(self):
        try:
            self.page_output = (get_word_output(self.run, self.page_number, self.word_lines)
                                if self.word_mode
                                else get_output(self.run, self.page_number, self.prefer_alternate))
            self.review = read_json(self.run / "corrections.json")
            self.ids = merge_ids(self.review, self.page_output.registries)
            self.corrections = self.review.get("sources", {}).get(self.page_output.source, {})
            if self.word_mode:
                sources = self.review.get("sources", {})
                self.corrections = {
                    f"{line}:{position}": sources[source][f"0:{token}"]
                    for (line, position), (source, token, _) in self.page_output.word_sites.items()
                    if f"0:{token}" in sources.get(source, {})
                }
        except (OSError, ValueError, KeyError, TypeError):
            self.page_output = PageOutput("Could not read the local output. Use Refresh to retry.")
            self.review = {}
            self.ids = {}
            self.corrections = {}
        self.crop = self.page_output.crop
        self.render_output()
        self.update_word_progress()
        self.sync_page_layout()
        self.schedule_redraw()
        if self.coverage_view and self.coverage_view.window.winfo_exists():
            self.coverage_view.refresh()

    def toggle_output_source(self):
        self.prefer_alternate = not self.prefer_alternate
        self.refresh()
        self.scroll_to_reading_start()

    def sync_page_layout(self):
        if self.page_image is None:
            return
        panel = self.active_layout_panel()
        if panel == "layout":
            self.embedded_layout.follow_page(self.page_number, self.page_image)
        elif panel == "yellow":
            _, plan = load_word_plan(self.run, self.page_number)
            lines, colours = self.new_box_layout(plan)
            self.new_box_view.show_page(
                self.page_number, self.page_image, lines, plan.get("paragraphs", []), crop_image=self.scan_image,
                box_colours=colours,
            )

    def active_layout_panel(self):
        selected = self.right_views.select()
        return next((panel for panel, layout in self.page_layouts.items()
                     if str(layout.window) == selected), "transcription")

    def new_box_layout(self, plan):
        saved = plan.get("lines", [])
        highlights = {tuple(box) for box in plan.get("highlights", [])}
        all_saved = {tuple(box) for line in saved for box in line["boxes"]}
        candidates = additional_boxes(self.current_reference_boxes(), all_saved)
        colours = {box: NEW_BOX_COLOUR for box in highlights & all_saved}
        colours.update((tuple(box), DUCTUS_CANDIDATE_COLOUR) for box in candidates)
        rows = []
        for line in saved:
            if line["boxes"]:
                baseline = median(box[3] for box in line["boxes"])
                rows.append((baseline, {"y": line["y"],
                                        "boxes": [box for box in line["boxes"] if tuple(box) in highlights]}))
        tolerance = max(4, round(self.page_image.height * 0.007))
        for box in sorted({tuple(candidate) for candidate in candidates}, key=lambda box: (box[3], box[0])):
            baseline, row = min(rows, key=lambda pair: abs(pair[0] - box[3]), default=(None, None))
            if row is None or abs(baseline - box[3]) > tolerance:
                row = {"y": (box[1] + box[3]) // 2, "boxes": []}
                rows.append((box[3], row))
            row["boxes"].append(list(box))
        return [row for _, row in rows if row["boxes"]], colours

    def show_coverage(self):
        if self.coverage_view is None or not self.coverage_view.window.winfo_exists():
            self.coverage_view = CoverageView(
                self.root, self.page_count, self.read_coverage, self.open_page, self.read_upwards.get
            )
        self.coverage_view.refresh(self.page_number)
        self.coverage_view.window.lift()
        self.coverage_view.window.focus_set()

    def show_word_images(self):
        if self.word_image_gallery is None or not self.word_image_gallery.window.winfo_exists():
            self.word_image_gallery = WordImageGallery(self.root, self.run, self.page_count)
        else:
            self.word_image_gallery.refresh()
        self.word_image_gallery.window.lift()
        self.word_image_gallery.window.focus_set()

    def show_box_comparison(self):
        try:
            if self.box_comparison is None or not self.box_comparison.window.winfo_exists():
                self.box_comparison = BoxComparison(self.root, self.run, self.page_image)
            else:
                self.box_comparison.refresh()
            self.box_comparison.window.lift()
        except (OSError, ValueError) as error:
            self.analysis_status.configure(text=f"Could not open box comparison: {error}")

    def read_coverage(self):
        state, pilot = read_outputs(self.run)
        return collect_coverage(state, pilot, read_json(self.run / "corrections.json"))

    def start_analysis(self, last_page):
        if self.analysis_process is not None:
            return
        first_page = self.page_number
        command = [
            sys.executable, str(ROOT / "transcribe_qwen4.py"), "--start", str(first_page),
            "--end", str(last_page), "--font", str(V101_FONT), "--output", str(self.run),
            "--fresh", "--keep-going",
        ]
        target = f"page {first_page}" if first_page == last_page else f"pages {first_page}–{last_page}"
        self.launch_analysis(command, target)

    def start_word_analysis(self):
        if not self.word_lines or self.analysis_process is not None:
            return
        command = [
            sys.executable, str(ROOT / "transcribe_words.py"), "--page", str(self.page_number),
            "--output", str(self.run), "--saved-boxes",
        ]
        self.launch_analysis(command, f"word crops on page {self.page_number}", word_job=True)

    def start_all_word_analysis(self):
        if self.analysis_process is not None:
            return
        command = [
            sys.executable, str(ROOT / "transcribe_words.py"), "--all-saved-boxes", "--output", str(self.run),
        ]
        self.launch_analysis(command, "saved word boxes across the PDF", word_job=True)

    def launch_analysis(self, command, target, *, word_job=False):
        self.cancel_box_edit()
        try:
            process = subprocess.Popen(
                command, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, encoding="utf-8", errors="replace",
            )
        except OSError as error:
            self.analysis_status.configure(text=f"Could not start analysis: {error}")
            return
        self.analysis_process = process
        self.stopping_analysis = False
        self.word_job = word_job
        self.active_word_progress = None
        self.analyse_page_button.state(["disabled"])
        self.analyse_range_button.state(["disabled"])
        self.analyse_all_words_button.state(["disabled"])
        self.stop_button.state(["!disabled"])
        self.update_box_controls()
        self.update_word_progress()
        self.analysis_status.configure(text=f"Starting local Qwen4 for {target}…")

        def watch():
            with process.stdout as stream:
                for line in stream:
                    self.analysis_events.put(line.strip())
            self.analysis_events.put(process.wait())

        threading.Thread(target=watch, daemon=True).start()
        self.analysis_poll_job = self.root.after(150, self.poll_analysis)

    def poll_analysis(self):
        self.analysis_poll_job = None
        output_changed = False
        while not self.analysis_events.empty():
            event = self.analysis_events.get()
            if isinstance(event, int):
                self.analysis_process = None
                self.analyse_page_button.state(["!disabled"])
                self.analyse_range_button.state(["!disabled"])
                self.analyse_all_words_button.state(["!disabled"])
                self.stop_button.state(["disabled"])
                if self.stopping_analysis:
                    self.analysis_status.configure(text="Analysis stopped. Saved pages are available.")
                output_changed = True
            elif event and (progress := re.fullmatch(r"PDF page (\d+) · Word boxes (\d+)/(\d+) processed", event)):
                self.active_word_progress = tuple(map(int, progress.groups()))
            elif event and not self.stopping_analysis:
                if event.startswith("Retrying PDF page "):
                    event = event.split(":", 1)[0] + " with adjusted input…"
                elif event.startswith(("Saved PDF page ", "Saved word ")) or " needs review:" in event:
                    output_changed = True
                self.analysis_status.configure(text=event if len(event) <= 165 else event[:162] + "…")
        if output_changed:
            self.refresh()
            self.update_box_controls()
        self.update_word_progress()
        if self.analysis_process is not None:
            self.analysis_poll_job = self.root.after(150, self.poll_analysis)

    def stop_analysis(self):
        if self.analysis_process is not None:
            self.stopping_analysis = True
            self.stop_button.state(["disabled"])
            self.analysis_status.configure(text="Stopping analysis…")
            with suppress(ProcessLookupError):
                self.analysis_process.terminate()
            self.update_box_controls()

    def update_word_progress(self):
        progress = self.page_output.word_progress if self.word_mode else None
        if self.word_job and (self.analysis_process is not None or not self.word_mode):
            progress = self.active_word_progress or progress
        if not progress:
            self.word_progress_row.pack_forget()
            return
        page, completed, total = progress
        self.word_progress_label.configure(text=f"PDF page {page} · {completed}/{total} word boxes processed")
        self.word_progress_bar.configure(maximum=max(1, total), value=completed)
        if not self.word_progress_row.winfo_manager():
            self.word_progress_row.pack(fill="x", before=self.main_split)

    def close(self):
        with suppress(OSError):
            self.save_session()
        self.close_window()

    def restart_viewer(self):
        try:
            self.save_session()
            subprocess.Popen(
                [sys.executable, str(ROOT / "view_transcription.py"), "--run", str(self.run)],
                cwd=ROOT, start_new_session=True,
            )
        except OSError as error:
            self.analysis_status.configure(text=f"Could not restart the viewer: {error}")
            return
        self.close_window()

    def close_window(self):
        self.stop_analysis()
        for job in (self.redraw_job, self.analysis_poll_job, self.restore_job):
            if job is not None:
                self.root.after_cancel(job)
        self.root.destroy()

    def save_session(self):
        panel = self.active_layout_panel()
        selected_box = None
        if self.selected_box is not None:
            row, index = self.selected_box
            selected_box = self.word_lines[row]["boxes"][index]
        selected_paragraph = (self.paragraphs[self.selected_paragraph]
                              if self.selected_paragraph is not None else None)
        session = {
            "page": self.page_number, "geometry": self.root.geometry(),
            "split": self.main_split.sashpos(0) if self.main_split.winfo_width() > 1 else None,
            "panel": panel,
            "word_mode": self.word_mode, "alternate": self.prefer_alternate,
            "ductus_candidates": self.show_reference_boxes.get(),
            "glyph_mode": self.glyph_mode.get(), "read_upwards": self.read_upwards.get(),
            "selected_box": selected_box, "selected_paragraph": selected_paragraph,
            "scan": [self.zoom, self.canvas.xview()[0], self.canvas.yview()[0]],
            "transcription": [self.output.xview()[0], self.output.yview()[0]],
        }
        if panel in self.page_layouts:
            layout = self.page_layouts[panel]
            session["layout"] = [layout.zoom, layout.canvas.xview()[0], layout.canvas.yview()[0]]
            session["selected_tile"] = layout.selected
        self.run.mkdir(parents=True, exist_ok=True)
        atomic_write(self.run / SESSION_FILE, json.dumps(session, indent=2) + "\n")

    def restore_session_view(self, session):
        self.restore_job = None
        self.root.update_idletasks()
        width = self.main_split.winfo_width()
        if width < 400:
            self.restore_job = self.root.after(30, self.restore_session_view, session)
            return
        if isinstance(session.get("split"), int):
            self.main_split.sashpos(0, min(width - 180, max(180, session["split"])))
            self.root.update_idletasks()
        if self.word_mode:
            selected = session.get("selected_box")
            self.selected_box = next((
                (row, index) for row, line in enumerate(self.word_lines)
                for index, box in enumerate(line["boxes"]) if box == selected
            ), None)
            paragraph = session.get("selected_paragraph")
            self.selected_paragraph = self.paragraphs.index(paragraph) if paragraph in self.paragraphs else None
            self.update_box_controls()
        self.zoom, x, y = session.get("scan", (1.0, 0, 0))
        if self.redraw_job is not None:
            self.root.after_cancel(self.redraw_job)
        self.draw_page()
        self.canvas.xview_moveto(x)
        self.canvas.yview_moveto(y)
        x, y = session.get("transcription", (0, 0))
        self.output.xview_moveto(x)
        self.output.yview_moveto(y)
        panel = self.active_layout_panel()
        if "layout" in session and panel in self.page_layouts:
            self.sync_page_layout()
            layout = self.page_layouts[panel]
            layout.zoom, x, y = session["layout"]
            layout.draw()
            layout.canvas.xview_moveto(x)
            layout.canvas.yview_moveto(y)
            tile = session.get("selected_tile")
            if tile in layout.tiles:
                layout.table.selection_set(tile)
                layout.table.see(tile)
                layout.select_tile()

    def scroll_to_reading_start(self):
        self.output.see("end-1c" if self.read_upwards.get() else "1.0")
        self.output.xview_moveto(int(self.is_mirrored()))

    def is_mirrored(self):
        return bool(self.page_output.font) and self.glyph_mode.get() == "mirrored"

    def change_glyph_mode(self):
        self.render_output()
        self.output.xview_moveto(int(self.is_mirrored()))

    def change_reading_direction(self):
        self.render_output()
        self.scroll_to_reading_start()
        if self.coverage_view and self.coverage_view.window.winfo_exists():
            self.coverage_view.show_selected()

    def render_output(self):
        label = self.page_output.label
        lines = apply_corrections(
            self.page_output.lines, self.page_output.registry, self.ids, self.corrections
        )
        self.status.configure(text=label)
        counts = PageCoverage(
            "", count_lines(
                self.page_output.lines,
                {"ids": self.ids, "sources": {self.page_output.source: self.corrections}},
                self.page_output.source,
            )
        ).counts
        self.coverage_summary.configure(text=f"{counts.label} identified" if counts.total else "")
        if self.crop:
            self.crop_button.pack(anchor="w", pady=(8, 0))
        else:
            self.crop_button.pack_forget()
        if self.page_output.alternate:
            self.source_button.configure(text=self.page_output.alternate)
            self.source_button.pack(anchor="w", pady=(8, 0))
        else:
            self.source_button.pack_forget()
        previous_scroll = self.output.yview()[0]
        previous_x = self.output.xview()[0]
        self.output.configure(state="normal")
        for tag, bindings in self.edit_tags.items():
            for sequence, command in bindings.items():
                self.output.tag_unbind(tag, sequence, command)
            self.output.tag_delete(tag)
        self.edit_tags.clear()
        self.output.delete("1.0", "end")
        self.glyph_photos.clear()
        self.text_value = "\n".join(" ".join(map(str, line)) for line in lines)
        for button in self.shape_buttons:
            button.configure(state="normal" if self.page_output.font else "disabled")
        mirrored = self.is_mirrored()
        if self.glyph_mode.get() != "ids" and self.page_output.font:
            self.load_transcription_images(lines, mirrored)
        display_rows = list(enumerate(lines))
        if self.read_upwards.get():
            display_rows.reverse()
        for display_index, (index, line) in enumerate(display_rows):
            if display_index:
                self.output.insert("end", "\n")
            positions = range(len(line) - 1, -1, -1) if mirrored else range(len(line))
            for offset, position in enumerate(positions):
                if offset:
                    self.output.insert("end", " ")
                glyph = line[position]
                tags = []
                original = self.page_output.lines[index][position]
                override = glyph_override(self.corrections, self.ids, index, position, original)
                if glyph == "?":
                    tags.append("uncertain")
                    if override == "?":
                        tags.append("marked-unknown")
                elif override is not None:
                    tags.append("corrected")
                if self.page_output.font and original != "|":
                    tags.append(self.edit_tag(index, position))
                corrected = "corrected" in tags
                photo = self.glyph_photos.get((glyph, corrected))
                if photo is None:
                    self.output.insert("end", str(glyph), tuple(tags))
                else:
                    start = self.output.index("end-1c")
                    self.output.image_create("end-1c", image=photo, align="center")
                    for tag in tags:
                        self.output.tag_add(tag, start, f"{start}+1c")
        if label == "Transcribed page" and not lines:
            self.output.insert("end", "Qwen4 reported no manuscript writing.", "empty")
        self.output.configure(state="disabled")
        self.output.yview_moveto(previous_scroll)
        self.output.xview_moveto(previous_x)
        self.copy_button.configure(state="normal" if lines else "disabled", text="Copy")
        if self.edit_tags:
            self.legend.configure(text="Click any glyph to edit   ·   | word gap")
        elif lines:
            self.legend.configure(text="? uncertain glyph   ·   | word gap")
        else:
            self.legend.configure(text="")

    def load_transcription_images(self, lines, mirrored):
        needed = {glyph for line in lines for glyph in line if isinstance(glyph, int)}
        references = {reference for reference, number in self.ids.items() if number in needed}
        corrected = {
            glyph
            for row, line in enumerate(lines)
            for position, glyph in enumerate(line)
            if isinstance(glyph, int) and glyph_override(
                self.corrections, self.ids, row, position, self.page_output.lines[row][position]
            ) is not None
        }
        try:
            for reference, shape in glyph_images(
                self.page_output.font, self.page_output.registry, self.run,
                only=references, background=PANEL,
            ):
                if mirrored:
                    shape = ImageOps.mirror(shape)
                shape.thumbnail((42, 34), Image.Resampling.LANCZOS)
                number = self.ids[reference]
                self.glyph_photos[number, False] = ImageTk.PhotoImage(shape, master=self.root)
                if number in corrected:
                    ImageDraw.Draw(shape).line(
                        (2, shape.height - 1, shape.width - 3, shape.height - 1), fill=CORRECTED
                    )
                    self.glyph_photos[number, True] = ImageTk.PhotoImage(shape, master=self.root)
        except OSError:
            self.status.configure(text=f"{self.page_output.label} · Some glyph shapes are unavailable")

    def edit_tag(self, line, position):
        tag = f"editable-{line}-{position}"
        self.edit_tags[tag] = {
            "<Enter>": self.output.tag_bind(tag, "<Enter>", lambda event: self.output.configure(cursor="hand2")),
            "<Leave>": self.output.tag_bind(tag, "<Leave>", lambda event: self.output.configure(cursor="xterm")),
            "<Button-1>": self.output.tag_bind(tag, "<Button-1>", lambda event: self.pick_glyph(line, position)),
        }
        return tag

    def pick_glyph(self, line, position):
        page = self.page_output
        raw = page.lines[line][position]
        original = next((reference for reference, entry in page.registry.items() if entry["id"] == raw), raw)
        current = glyph_override(self.corrections, self.ids, line, position, raw)
        if current is None:
            current = original
        glyph_number = sum(glyph != "|" for glyph in page.lines[line][:position + 1])
        preview = None
        site = page.word_sites.get((line, position))
        if site:
            source, token, box = site
            preview = self.page_image.crop(tuple(box))
        else:
            source, token = page.source, position
        if not site and page.crop:
            preview = self.page_image.crop(tuple(page.crop))
        elif not site and page.review_crops and page.review_crops[line]:
            with suppress(OSError):
                with Image.open(self.run / page.review_crops[line]) as image:
                    preview = image.convert("RGB")
        try:
            glyphs = list(glyph_images(page.font, page.registry, self.run))
        except OSError as error:
            messagebox.showerror("Could not load glyphs", str(error), parent=self.root)
            return "break"

        def choose(reference):
            try:
                if reference == original:
                    reference = None
                save_correction(self.run, page.registries, source, 0 if site else line, token, reference)
            except (OSError, ValueError) as error:
                messagebox.showerror("Could not save glyph", str(error), parent=self.root)
                return False
            self.refresh()
            return True

        self.picker = GlyphPicker(
            self.root, line, glyph_number, glyphs, self.ids, original, current, preview, choose
        )
        return "break"

    def copy_output(self):
        self.root.clipboard_clear()
        self.root.clipboard_append(self.text_value)
        self.copy_button.configure(text="Copied")

    def zoom_at_pointer(self, event):
        upwards = getattr(event, "num", 0) == 4 or getattr(event, "delta", 0) > 0
        self.adjust_zoom(1.25 if upwards else 0.8, (event.x, event.y))
        return "break"

    def toggle_word_mode(self):
        self.word_mode = not self.word_mode
        self.selected_box = None
        self.selected_paragraph = None
        self.cancel_box_edit()
        if self.word_mode:
            self.word_controls.pack(fill="x", before=self.scan_area)
            self.load_current_word_boxes()
            self.canvas.focus_set()
        else:
            self.word_controls.pack_forget()
        self.word_mode_button.configure(text="Hide boxes" if self.word_mode else "Word boxes")
        self.refresh()

    def load_current_word_boxes(self):
        _, plan = load_word_plan(self.run, self.page_number)
        self.word_lines = plan.get("lines", [])
        self.highlighted_boxes = {tuple(box) for box in plan.get("highlights", [])}
        self.paragraphs = plan.get("paragraphs", [])
        if self.current_reference_boxes():
            self.reference_button.pack(side="left", padx=(8, 0))
        else:
            self.reference_button.pack_forget()
        if not plan and self.page_number in PAGE_REGIONS:
            self.word_lines = plan_words(self.page_image, PAGE_REGIONS[self.page_number])
            self.save_current_word_boxes()
        self.update_box_controls()

    def current_reference_boxes(self):
        if self.reference_boxes is None:
            if self.page_number == COMPARISON_PAGE:
                self.reference_boxes = []
                with suppress(OSError, ValueError):
                    registration = read_json(REGISTRATION)
                    if tuple(registration.get("pdf_size", [])) == self.page_image.size:
                        self.reference_boxes = registration.get("boxes", [])
            else:
                self.reference_boxes = ductus_word_boxes(self.page_number, self.page_image.size)
        return self.reference_boxes

    def update_box_controls(self):
        idle = self.analysis_process is None
        picked = self.selected_box is not None
        paragraph = self.selected_paragraph is not None
        self.box_page_button.configure(state="normal" if idle else "disabled")
        self.area_button.configure(state="normal" if idle else "disabled")
        self.paragraph_button.configure(state="normal" if idle else "disabled")
        self.draw_box_button.configure(
            state="normal" if idle else "disabled", text="Redraw box" if picked else "Draw box",
        )
        self.delete_box_button.configure(
            state="normal" if idle and (picked or paragraph) else "disabled",
            text="Delete paragraph" if paragraph else "Delete box",
        )
        self.tall_box_button.configure(state="normal" if idle and self.word_lines else "disabled")
        self.read_words_button.configure(state="normal" if idle and self.word_lines else "disabled")
        self.stop_words_button.configure(
            state="normal" if not idle and self.word_job and not self.stopping_analysis else "disabled"
        )

    def save_current_word_boxes(self):
        self.highlighted_boxes.intersection_update(self.current_box_coordinates())
        save_word_plan(
            self.run, self.page_number, self.page_image, self.word_lines,
            paragraphs=self.paragraphs, highlights=self.highlighted_boxes,
        )
        if (self.page_number == COMPARISON_PAGE and self.box_comparison
                and self.box_comparison.window.winfo_exists()):
            self.box_comparison.refresh()
        if self.word_image_gallery and self.word_image_gallery.window.winfo_exists():
            layout = self.word_image_gallery.page_layout
            if layout and layout.window.winfo_exists():
                layout.refresh()

    def box_current_page(self):
        if self.analysis_process is not None:
            return
        self.cancel_box_edit()
        current_count = sum(len(line["boxes"]) for line in self.word_lines)
        proposed = box_page_words(self.page_image, self.page_number, self.word_lines, paragraphs=self.paragraphs)
        total = sum(len(line["boxes"]) for line in proposed)
        if total > current_count:
            previous = self.current_box_coordinates()
            self.word_lines = proposed
            self.highlighted_boxes.update(self.current_box_coordinates() - previous)
            self.selected_box = None
            self.selected_paragraph = None
            self.commit_box_edit()
            message = f"Added {total - current_count} proposed word boxes on PDF page {self.page_number}."
        elif total:
            message = "The detector found no additional word boxes."
        else:
            message = "The detector found no word boxes on this page."
        self.analysis_status.configure(text=message)

    def extend_tall_boxes(self):
        updated = include_tall_strokes(self.page_image, self.word_lines)
        expanded = sum(
            old[1] != new[1]
            for old_line, new_line in zip(self.word_lines, updated)
            for old, new in zip(old_line["boxes"], new_line["boxes"])
        )
        if expanded:
            self.highlighted_boxes = {
                tuple(new) for old_line, new_line in zip(self.word_lines, updated)
                for old, new in zip(old_line["boxes"], new_line["boxes"])
                if tuple(old) in self.highlighted_boxes
            }
            self.word_lines = updated
            self.commit_box_edit()
            self.analysis_status.configure(text=f"Extended {expanded} word boxes for tall strokes.")
        else:
            self.analysis_status.configure(text="The saved boxes already include the detected tall strokes.")

    def begin_word_box(self):
        self.begin_box_edit("replace" if self.selected_box is not None else "add")

    def draw_box_shortcut(self, _event):
        if self.word_mode and self.analysis_process is None:
            self.begin_box_edit("add")
            return "break"

    def begin_box_edit(self, mode):
        self.cancel_box_edit()
        self.box_edit = mode
        self.box_start = None
        self.canvas.focus_set()
        self.canvas.configure(cursor="crosshair")
        prompt = {
            "area": "Drag a text region.", "paragraph": "Drag around the paragraph or text block.",
        }.get(mode, "Drag the edges of a word box.")
        self.analysis_status.configure(text=prompt)

    def cancel_box_edit(self):
        if self.box_edit is not None and self.analysis_process is None:
            self.analysis_status.configure(text="")
        self.box_edit = None
        self.box_start = None
        self.box_resize = None
        self.canvas.delete("word-drawing")
        self.canvas.configure(cursor="")

    def scan_position(self, x, y):
        offset_x, offset_y, scale, _, _ = self.image_transform
        return (
            min(self.page_image.width, max(0, round((self.canvas.canvasx(x) - offset_x) / scale))),
            min(self.page_image.height, max(0, round((self.canvas.canvasy(y) - offset_y) / scale))),
        )

    def draw_word_boxes(self):
        self.canvas.delete("paragraph-box")
        self.canvas.delete("word-box")
        self.canvas.delete("reference-box")
        if not self.word_mode or self.image_transform is None:
            return
        offset_x, offset_y, scale, _, _ = self.image_transform
        for index, (x0, y0, x1, y1) in enumerate(self.paragraphs):
            self.canvas.create_rectangle(
                offset_x + x0 * scale, offset_y + y0 * scale,
                offset_x + x1 * scale, offset_y + y1 * scale,
                outline=AMBER, dash=(5, 3), width=3 if index == self.selected_paragraph else 1,
                tags=("paragraph-box",),
            )
        for row, line in enumerate(self.word_lines):
            for index, (x0, y0, x1, y1) in enumerate(line["boxes"]):
                selected = (row, index) == self.selected_box
                highlighted = (x0, y0, x1, y1) in self.highlighted_boxes
                colour = CORRECTED if selected else "#d96e57"
                if highlighted:
                    colour = NEW_BOX_COLOUR
                self.canvas.create_rectangle(
                    offset_x + x0 * scale, offset_y + y0 * scale,
                    offset_x + x1 * scale, offset_y + y1 * scale,
                    outline=colour,
                    width=3 if selected else 2 if highlighted else 1,
                    tags=("word-box", "new-word-box") if highlighted else ("word-box",),
                )
        self.canvas.tag_raise("new-word-box")
        if self.reference_boxes and self.show_reference_boxes.get():
            saved = self.current_box_coordinates()
            for x0, y0, x1, y1 in additional_boxes(self.reference_boxes, saved):
                self.canvas.create_rectangle(
                    offset_x + x0 * scale, offset_y + y0 * scale,
                    offset_x + x1 * scale, offset_y + y1 * scale,
                    outline=DUCTUS_CANDIDATE_COLOUR, dash=(4, 3), width=2, tags=("reference-box",),
                )

    def current_box_coordinates(self):
        return {tuple(box) for line in self.word_lines for box in line["boxes"]}

    def select_word_box(self, x, y):
        choices = [
            ((x1 - x0) * (y1 - y0), row, index)
            for row, line in enumerate(self.word_lines)
            for index, (x0, y0, x1, y1) in enumerate(line["boxes"])
            if x0 <= x <= x1 and y0 <= y <= y1
        ]
        self.selected_box = min(choices)[1:] if choices else None
        paragraphs = [
            ((x1 - x0) * (y1 - y0), index)
            for index, (x0, y0, x1, y1) in enumerate(self.paragraphs)
            if x0 <= x <= x1 and y0 <= y <= y1
        ] if self.selected_box is None else []
        self.selected_paragraph = min(paragraphs)[1] if paragraphs else None
        self.canvas.focus_set()
        self.update_box_controls()
        self.draw_word_boxes()

    def box_edge_at(self, x, y):
        if not self.word_mode or self.image_transform is None or self.analysis_process is not None:
            return None
        x, y = self.canvas.canvasx(x), self.canvas.canvasy(y)
        offset_x, offset_y, scale, _, _ = self.image_transform
        hits = []
        for row, line in enumerate(self.word_lines):
            for index, box in enumerate(line["boxes"]):
                left, top, right, bottom = [
                    offset + value * scale
                    for offset, value in zip((offset_x, offset_y, offset_x, offset_y), box)
                ]
                margin_x = min(5, (right - left) / 4)
                margin_y = min(5, (bottom - top) / 4)
                if not (left - margin_x <= x <= right + margin_x
                        and top - margin_y <= y <= bottom + margin_y):
                    continue
                edges = []
                distances = []
                for first, last, position, margin, start, end in (
                    (left, right, x, margin_x, 0, 2), (top, bottom, y, margin_y, 1, 3),
                ):
                    distance, edge = min((abs(position - first), start), (abs(position - last), end))
                    if distance <= margin:
                        edges.append(edge)
                        distances.append(distance)
                if edges:
                    hits.append(((row, index) != self.selected_box, min(distances), row, index, edges))
        if not hits:
            return None
        _, _, row, index, edges = min(hits)
        return (row, index), edges

    @staticmethod
    def resize_cursor(edges):
        if len(edges) == 2:
            return "sizing"
        return "sb_v_double_arrow" if edges[0] % 2 else "sb_h_double_arrow"

    def hover_box_edge(self, event):
        if self.box_edit or self.box_resize or self.drag_origin is not None:
            return
        hit = self.box_edge_at(event.x, event.y)
        self.canvas.configure(cursor=self.resize_cursor(hit[1]) if hit else "")

    def resized_box(self, x, y):
        edges, original, origin, _ = self.box_resize
        point = self.scan_position(x, y)
        box = original.copy()
        for edge in edges:
            axis = edge % 2
            minimum = min(6, original[axis + 2] - original[axis])
            value = original[edge] + point[axis] - origin[axis]
            if edge < 2:
                box[edge] = max(0, min(original[edge + 2] - minimum, value))
            else:
                box[edge] = min(self.page_image.size[axis], max(original[edge - 2] + minimum, value))
        return box

    def replace_selected_box(self, box):
        row, index = self.selected_box
        boxes = self.word_lines[row]["boxes"]
        previous = tuple(boxes[index])
        if previous in self.highlighted_boxes:
            self.highlighted_boxes.remove(previous)
            self.highlighted_boxes.add(tuple(box))
        boxes[index] = box
        boxes.sort(key=lambda word: word[2], reverse=True)
        self.selected_box = (row, boxes.index(box))

    def finish_word_box(self, x, y):
        if self.box_start is None:
            return
        start_x, start_y = self.box_start
        end_x, end_y = self.scan_position(x, y)
        left, right = sorted((start_x, end_x))
        top, bottom = sorted((start_y, end_y))
        mode = self.box_edit
        self.cancel_box_edit()
        if right - left < 6 or bottom - top < 6:
            return
        box = [left, top, right, bottom]
        previous = self.current_box_coordinates()
        if mode == "paragraph":
            if box not in self.paragraphs:
                self.paragraphs.append(box)
            self.selected_box = None
            self.selected_paragraph = self.paragraphs.index(box)
            self.word_lines = box_page_words(
                self.page_image, self.page_number, self.word_lines, paragraphs=[box],
            )
        elif mode == "area":
            width, height = self.page_image.size
            area = tuple(round(1000 * pixel / length)
                         for pixel, length in zip(box, (width, height, width, height)))
            self.word_lines = plan_words(self.page_image, [area])
            self.selected_box = None
            self.selected_paragraph = None
        elif mode == "replace" and self.selected_box is not None:
            self.replace_selected_box(box)
        else:
            self.selected_paragraph = None
            middle = (top + bottom) // 2
            near = min(self.word_lines, key=lambda line: abs(line["y"] - middle), default=None)
            if near is None or abs(near["y"] - middle) > self.page_image.height * 0.016:
                near = {"y": middle, "boxes": []}
                self.word_lines.append(near)
                self.word_lines.sort(key=lambda line: line["y"], reverse=True)
            near["boxes"].append(box)
            near["boxes"].sort(key=lambda word: word[2], reverse=True)
            self.selected_box = (self.word_lines.index(near), near["boxes"].index(box))
        if mode != "replace":
            self.highlighted_boxes.update(self.current_box_coordinates() - previous)
        self.commit_box_edit()

    def delete_word_box(self, _event=None):
        if not self.word_mode or self.analysis_process is not None:
            return
        if self.selected_box is None and self.selected_paragraph is None:
            return
        self.cancel_box_edit()
        if self.selected_paragraph is not None:
            self.paragraphs.pop(self.selected_paragraph)
            self.selected_paragraph = None
            self.commit_box_edit()
            return "break"
        row, index = self.selected_box
        self.word_lines[row]["boxes"].pop(index)
        if not self.word_lines[row]["boxes"]:
            self.word_lines.pop(row)
        self.selected_box = None
        self.commit_box_edit()
        return "break"

    def commit_box_edit(self):
        self.save_current_word_boxes()
        self.update_box_controls()
        self.refresh()

    def start_pan(self, event):
        if self.box_edit and self.image_transform is not None:
            self.box_start = self.scan_position(event.x, event.y)
            self.box_anchor = (self.canvas.canvasx(event.x), self.canvas.canvasy(event.y))
            return "break"
        hit = self.box_edge_at(event.x, event.y)
        if hit:
            self.selected_box, edges = hit
            self.selected_paragraph = None
            row, index = self.selected_box
            self.box_resize = (
                edges, self.word_lines[row]["boxes"][index],
                self.scan_position(event.x, event.y), (event.x, event.y),
            )
            self.canvas.focus_set()
            self.canvas.configure(cursor=self.resize_cursor(edges))
            self.draw_word_boxes()
            self.update_box_controls()
            return "break"
        self.drag_origin = (event.x, event.y)
        self.canvas.scan_mark(event.x, event.y)
        self.canvas.configure(cursor="fleur")
        return "break"

    def drag_page(self, event):
        if self.box_resize:
            highlighted = tuple(self.box_resize[1]) in self.highlighted_boxes
            left, top, right, bottom = self.resized_box(event.x, event.y)
            offset_x, offset_y, scale, _, _ = self.image_transform
            self.canvas.delete("word-drawing")
            self.canvas.create_rectangle(
                offset_x + left * scale, offset_y + top * scale,
                offset_x + right * scale, offset_y + bottom * scale,
                outline=NEW_BOX_COLOUR if highlighted else CORRECTED, width=2, tags=("word-drawing",),
            )
            return "break"
        if self.box_edit:
            if self.box_start is not None:
                self.canvas.delete("word-drawing")
                self.canvas.create_rectangle(
                    *self.box_anchor, self.canvas.canvasx(event.x), self.canvas.canvasy(event.y),
                    outline=NEW_BOX_COLOUR if self.box_edit == "add" else CORRECTED,
                    width=2, tags=("word-drawing",),
                )
            return "break"
        self.canvas.scan_dragto(event.x, event.y, gain=1)
        return "break"

    def end_pan(self, event):
        if self.box_resize:
            original = self.box_resize[1]
            start_x, start_y = self.box_resize[3]
            box = self.resized_box(event.x, event.y)
            self.cancel_box_edit()
            if box != original and max(abs(event.x - start_x), abs(event.y - start_y)) >= 2:
                self.replace_selected_box(box)
                self.commit_box_edit()
            self.hover_box_edge(event)
            return "break"
        if self.box_edit:
            self.finish_word_box(event.x, event.y)
            return "break"
        self.canvas.configure(cursor="")
        origin = self.drag_origin
        self.drag_origin = None
        if self.word_mode and origin and self.image_transform is not None:
            if abs(origin[0] - event.x) + abs(origin[1] - event.y) < 5:
                self.select_word_box(*self.scan_position(event.x, event.y))
        return "break"

    def schedule_redraw(self, _event=None):
        if self.redraw_job is not None:
            self.root.after_cancel(self.redraw_job)
        self.redraw_job = self.root.after(70, self.draw_page)

    def draw_page(self):
        self.redraw_job = None
        if self.page_image is None:
            return
        width, height = self.canvas.winfo_width(), self.canvas.winfo_height()
        if width < 40 or height < 40:
            return
        fit = min((width - 32) / self.page_image.width, (height - 32) / self.page_image.height)
        scale = fit * self.zoom
        target = (max(1, round(self.page_image.width * scale)),
                  max(1, round(self.page_image.height * scale)))
        view_width, view_height = max(width, target[0] + 32), max(height, target[1] + 32)
        offset_x, offset_y = (view_width - target[0]) // 2, (view_height - target[1]) // 2
        self.photo = ImageTk.PhotoImage(self.scan_image.resize(target, Image.Resampling.BICUBIC))
        self.canvas.delete("all")
        self.canvas.create_image(offset_x, offset_y, image=self.photo, anchor="nw")
        self.canvas.configure(scrollregion=(0, 0, view_width, view_height))
        self.image_transform = offset_x, offset_y, scale, view_width, view_height
        self.zoom_label.configure(text=f"{round(self.zoom * 100)}%")
        if self.crop:
            x0, y0, x1, y1 = self.crop
            coords = (offset_x + x0 * scale, offset_y + y0 * scale,
                      offset_x + x1 * scale, offset_y + y1 * scale)
            self.canvas.create_rectangle(*coords, outline=AMBER, width=2)
        self.draw_word_boxes()

    def adjust_zoom(self, multiplier, anchor=None):
        zoom = max(1.0, min(5.0, self.zoom * multiplier))
        if self.image_transform is None or zoom == self.zoom:
            return
        x, y = anchor if anchor is not None else (
            self.canvas.winfo_width() / 2, self.canvas.winfo_height() / 2
        )
        offset_x, offset_y, scale, _, _ = self.image_transform
        source_x = (self.canvas.canvasx(x) - offset_x) / scale
        source_y = (self.canvas.canvasy(y) - offset_y) / scale
        self.zoom = zoom
        if self.redraw_job is not None:
            self.root.after_cancel(self.redraw_job)
        self.draw_page()
        offset_x, offset_y, scale, width, height = self.image_transform
        self.canvas.xview_moveto((offset_x + source_x * scale - x) / width)
        self.canvas.yview_moveto((offset_y + source_y * scale - y) / height)

    def fit_page(self):
        self.zoom = 1.0
        self.canvas.xview_moveto(0)
        self.canvas.yview_moveto(0)
        self.schedule_redraw()

    def focus_crop(self):
        if not self.crop:
            return
        self.zoom = 3.2
        if self.redraw_job is not None:
            self.root.after_cancel(self.redraw_job)
        self.draw_page()
        x0, y0, x1, y1 = self.crop
        self.canvas.xview_moveto((x0 + x1) / (2 * self.page_image.width) - 0.18)
        self.canvas.yview_moveto((y0 + y1) / (2 * self.page_image.height) - 0.18)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--page", type=int, help="PDF page to open (default: last viewed page, or 3)")
    parser.add_argument("--run", type=Path, default=DEFAULT_RUN, help="transcription output folder")
    args = parser.parse_args()
    root = tk.Tk()
    try:
        Viewer(root, args.run.resolve(), args.page)
    except ValueError as error:
        root.destroy()
        parser.error(str(error))
    root.mainloop()


if __name__ == "__main__":
    main()
