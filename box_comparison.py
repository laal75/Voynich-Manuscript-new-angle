"""Compare saved word boxes with VoynichDuctus boxes registered to PDF page 4."""

import tkinter as tk
from tkinter import ttk

from PIL import Image, ImageDraw, ImageFont, ImageTk

from glyph_review import read_json
from transcribe_qwen4 import ROOT, render_page
from transcribe_words import load_word_plan


PAGE = 4
REGISTRATION = ROOT / "assistated" / "page-004-ductus-overlay.json"
SAVED_COLOUR = "#087760"
DUCTUS_COLOUR = "#b6422e"
NEW_BOX_COLOUR = "#ff8900"
DUCTUS_CANDIDATE_COLOUR = "#ffe000"


def additional_boxes(imported, saved):
    additional = []
    for candidate in imported:
        left, top, right, bottom = candidate
        area = (right - left) * (bottom - top)
        if area <= 0:
            continue
        for x0, y0, x1, y1 in saved:
            overlap = max(0, min(right, x1) - max(left, x0)) * max(0, min(bottom, y1) - max(top, y0))
            union = area + (x1 - x0) * (y1 - y0) - overlap
            if overlap >= 0.75 * area or overlap >= 0.35 * union:
                break
        else:
            additional.append(candidate)
    return additional


def render_box_comparison(page, run):
    registration = read_json(REGISTRATION)
    if not registration or tuple(registration["pdf_size"]) != page.size:
        raise ValueError("The page 4 word-box registration does not match this scan.")
    _, plan = load_word_plan(run, PAGE)
    saved = [box for line in plan.get("lines", []) for box in line["boxes"]]
    imported = registration["boxes"]
    new_imports = {tuple(box) for box in additional_boxes(imported, saved)}
    new_saved = {tuple(box) for box in plan.get("highlights", [])}
    width, height = page.size
    margin, header, gap, footer = 24, 77, 32, 58
    image = Image.new("RGB", (width * 2 + margin * 2 + gap, height + header + footer), "#f6f1e8")
    draw = ImageDraw.Draw(image)
    face = ImageFont.truetype("DejaVuSans-Bold.ttf", 31)
    small = ImageFont.truetype("DejaVuSans.ttf", 24)
    for panel, (title, boxes, colour) in enumerate((
        ("Saved viewer boxes", saved, SAVED_COLOUR), ("VoynichDuctus boxes", imported, DUCTUS_COLOUR),
    )):
        x = margin + panel * (width + gap)
        draw.text((x, 20), f"{title}  ·  {len(boxes)}", fill=colour, font=face)
        overlay = page.copy()
        box_draw = ImageDraw.Draw(overlay)
        highlights = new_imports if panel else new_saved
        for box in sorted(boxes, key=lambda box: tuple(box) in highlights):
            if panel == 1 and tuple(box) in new_imports:
                box_draw.rectangle(box, outline="#49402b", width=5)
                inner = (box[0] + 1, box[1] + 1, box[2] - 1, box[3] - 1)
                box_draw.rectangle(inner, outline=DUCTUS_CANDIDATE_COLOUR, width=3)
            elif panel == 0 and tuple(box) in new_saved:
                box_draw.rectangle(box, outline=NEW_BOX_COLOUR, width=3)
            else:
                box_draw.rectangle(box, outline=colour, width=3)
        image.paste(overlay, (x, header))
    draw.text((margin, header + height + 12),
              "PDF page 4 (f1v) · Orange marks new saved boxes · Yellow marks additional Ductus candidates",
              fill="#37352e", font=small)
    return image


class BoxComparison:
    def __init__(self, parent, run, page):
        self.run = run
        self.page = page
        self.zoom = 1.0
        self.transform = None
        self.photo = None
        self.window = tk.Toplevel(parent, background=parent.cget("background"))
        self.window.title("Word box comparison · PDF page 4")
        self.window.geometry("1280x880")
        self.window.minsize(630, 400)
        self.window.bind("<Escape>", lambda event: self.window.destroy())

        toolbar = ttk.Frame(self.window, padding=(12, 8))
        toolbar.pack(fill="x")
        ttk.Label(toolbar, text="Word box comparison", style="Title.TLabel").pack(side="left")
        ttk.Button(toolbar, text="Refresh", command=self.refresh).pack(side="right")
        ttk.Button(toolbar, text="Fit", command=self.fit).pack(side="right", padx=(0, 6))
        self.zoom_label = ttk.Label(toolbar, width=6, anchor="center")
        self.zoom_label.pack(side="right")
        self.canvas = tk.Canvas(self.window, background="#25292b", highlightthickness=0)
        self.canvas.pack(fill="both", expand=True, padx=12, pady=(0, 12))
        self.canvas.bind("<Configure>", lambda event: self.draw())
        self.canvas.bind("<ButtonPress-1>", self.mark)
        self.canvas.bind("<B1-Motion>", lambda event: self.canvas.scan_dragto(event.x, event.y, gain=1))
        self.canvas.bind("<ButtonRelease-1>", lambda event: self.canvas.configure(cursor=""))
        for sequence in ("<MouseWheel>", "<Button-4>", "<Button-5>"):
            self.canvas.bind(sequence, self.zoom_at_pointer)
        self.refresh()

    def mark(self, event):
        self.canvas.scan_mark(event.x, event.y)
        self.canvas.configure(cursor="fleur")

    def refresh(self):
        self.image = render_box_comparison(self.page, self.run)
        self.draw()

    def fit(self):
        self.zoom = 1.0
        self.draw()
        self.canvas.xview_moveto(0)
        self.canvas.yview_moveto(0)

    def draw(self):
        width, height = self.canvas.winfo_width(), self.canvas.winfo_height()
        if min(width, height) < 40:
            return
        scale = min((width - 16) / self.image.width, (height - 16) / self.image.height) * self.zoom
        size = (max(1, round(self.image.width * scale)), max(1, round(self.image.height * scale)))
        view_width, view_height = max(width, size[0] + 16), max(height, size[1] + 16)
        x, y = (view_width - size[0]) // 2, (view_height - size[1]) // 2
        self.photo = ImageTk.PhotoImage(self.image.resize(size, Image.Resampling.BICUBIC), master=self.window)
        self.canvas.delete("all")
        self.canvas.create_image(x, y, image=self.photo, anchor="nw")
        self.canvas.configure(scrollregion=(0, 0, view_width, view_height))
        self.transform = (x, y, scale, view_width, view_height)
        self.zoom_label.configure(text=f"{self.zoom:.0%}")

    def zoom_at_pointer(self, event):
        up = getattr(event, "num", 0) == 4 or getattr(event, "delta", 0) > 0
        zoom = min(3.0, max(1.0, self.zoom * (1.25 if up else 0.8)))
        if self.transform is None or self.zoom == zoom:
            return "break"
        x, y, scale, _, _ = self.transform
        anchor_x = (self.canvas.canvasx(event.x) - x) / scale
        anchor_y = (self.canvas.canvasy(event.y) - y) / scale
        self.zoom = zoom
        self.draw()
        x, y, scale, width, height = self.transform
        self.canvas.xview_moveto((x + anchor_x * scale - event.x) / width)
        self.canvas.yview_moveto((y + anchor_y * scale - event.y) / height)
        return "break"


def save_preview(run, path):
    render_box_comparison(render_page(PAGE), run).save(path)
