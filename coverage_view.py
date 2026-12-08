"""Page and line coverage based on the saved glyph positions."""

import tkinter as tk
from dataclasses import dataclass
from tkinter import ttk

from glyph_review import glyph_override, source_key


@dataclass(frozen=True)
class Counts:
    total: int
    model: int
    manual: int

    @property
    def identified(self):
        return self.model + self.manual

    @property
    def unidentified(self):
        return self.total - self.identified

    @property
    def percentage(self):
        return 100 * self.identified / self.total if self.total else 0

    @property
    def label(self):
        if not self.total:
            return "—"
        percent = self.identified * 1000 // self.total / 10
        return f"{self.identified}/{self.total} ({percent:g}%)"


@dataclass(frozen=True)
class PageCoverage:
    scope: str
    lines: tuple = ()
    error: str = ""

    @property
    def counts(self):
        return Counts(
            sum(line.total for line in self.lines),
            sum(line.model for line in self.lines),
            sum(line.manual for line in self.lines),
        )


def count_lines(lines, review, source):
    edits = review.get("sources", {}).get(source, {})
    ids = review.get("ids", {})
    counts = []
    for row, line in enumerate(lines):
        total = model = manual = 0
        for column, glyph in enumerate(line):
            if glyph == "|":
                continue
            total += 1
            override = glyph_override(edits, ids, row, column, glyph)
            if override in ids:
                manual += 1
            elif override is None and isinstance(glyph, int):
                model += 1
        counts.append(Counts(total, model, manual))
    return tuple(counts)


def collect_coverage(state, pilot, review):
    settings = state.get("settings", {})
    result = {
        int(number): PageCoverage("Needs review", error=error)
        for number, error in state.get("failures", {}).items()
    }
    if "pdf_page" in pilot:
        number = pilot["pdf_page"]
        counts = count_lines([pilot["glyphs"]], review, source_key("pilot", number, pilot))
        failure = result.get(number)
        result[number] = PageCoverage("Pilot line only", counts, error=failure.error if failure else "")
    for number_text, page in state.get("drafts", {}).items():
        number = int(number_text)
        if number == pilot.get("pdf_page"):
            continue
        key = source_key("draft", number, [settings, page])
        counts = count_lines([line["glyphs"] for line in page], review, key)
        result[number] = PageCoverage("Review draft", counts)
    for number_text, page in state.get("pages", {}).items():
        number = int(number_text)
        key = source_key("transcription", number, [settings, page])
        counts = count_lines([line["glyphs"] for line in page], review, key)
        scope = "Saved page output" if any(line.total for line in counts) else "No glyphs reported"
        result[number] = PageCoverage(scope, counts)
    return result


class CoverageView:
    def __init__(self, parent, page_count, load, open_page, read_upwards):
        self.window = tk.Toplevel(parent, background=parent.cget("background"))
        self.window.title("Recognition coverage")
        self.window.geometry("950x680")
        self.window.minsize(720, 440)
        self.window.bind("<Escape>", lambda event: self.window.destroy())
        self.page_count = page_count
        self.load = load
        self.open_page = open_page
        self.read_upwards = read_upwards
        self.results = {}

        header = ttk.Frame(self.window, padding=(16, 12))
        header.pack(fill="x")
        ttk.Label(header, text="Recognition coverage", style="Title.TLabel").pack(side="left")
        ttk.Button(header, text="Refresh", command=self.refresh).pack(side="right")

        body = ttk.Frame(self.window, padding=(16, 0, 16, 0))
        body.pack(fill="both", expand=True)
        body.columnconfigure(0, weight=2)
        body.columnconfigure(1, weight=3)
        body.rowconfigure(0, weight=1)
        pages = ttk.Frame(body, style="Panel.TFrame", padding=(12, 10))
        pages.grid(row=0, column=0, sticky="nsew", padx=(0, 8))
        detail = ttk.Frame(body, style="Panel.TFrame", padding=(12, 10))
        detail.grid(row=0, column=1, sticky="nsew")
        ttk.Label(pages, text="PDF pages", style="Heading.TLabel").pack(anchor="w", pady=(0, 8))
        self.pages = self.table(pages, (("Page", 48), ("Identified", 106), ("Scope", 139)))
        self.pages.bind("<<TreeviewSelect>>", lambda event: self.show_selected())
        self.pages.bind("<Double-1>", lambda event: self.open_selected())
        self.pages.bind("<Return>", lambda event: self.open_selected())

        top = ttk.Frame(detail, style="Panel.TFrame")
        top.pack(fill="x")
        self.title = ttk.Label(top, style="Heading.TLabel")
        self.title.pack(side="left")
        ttk.Button(top, text="Open page", command=self.open_selected).pack(side="right")
        self.summary = ttk.Label(detail, style="Panel.TLabel")
        self.summary.pack(anchor="w", pady=(7, 4))
        self.bar = ttk.Progressbar(detail, mode="determinate", maximum=100,
                                   style="Coverage.Horizontal.TProgressbar")
        self.bar.pack(fill="x", pady=(0, 9))
        self.scope = ttk.Label(detail, style="Status.TLabel", wraplength=410)
        self.scope.pack(anchor="w", pady=(0, 10))
        self.lines = self.table(detail, (
            ("Line", 50), ("Identified", 105), ("Qwen4", 65), ("Manual", 65), ("Unknown", 75),
        ))
        self.notice = ttk.Label(self.window, padding=(16, 10),
                                text="Coverage counts saved glyph positions. Accuracy needs a reference transcription.")
        self.notice.pack(fill="x", side="bottom")

    @staticmethod
    def table(parent, columns):
        frame = ttk.Frame(parent, style="Panel.TFrame")
        frame.pack(fill="both", expand=True)
        keys = [name for name, _ in columns]
        tree = ttk.Treeview(frame, columns=keys, show="headings", selectmode="browse",
                            style="Coverage.Treeview")
        scroll = ttk.Scrollbar(frame, orient="vertical", command=tree.yview)
        tree.configure(yscrollcommand=scroll.set)
        scroll.pack(side="right", fill="y")
        tree.pack(side="left", fill="both", expand=True)
        for name, width in columns:
            tree.heading(name, text=name)
            tree.column(name, width=width, minwidth=40, anchor="w" if name == "Scope" else "center")
        return tree

    def refresh(self, page=None):
        selected = self.pages.selection()
        number = page if page is not None else int(selected[0]) if selected else 1
        try:
            self.results = self.load()
        except (OSError, ValueError, TypeError, KeyError):
            self.notice.configure(text="Could not read the saved coverage data. Use Refresh to retry.")
            return
        self.notice.configure(text="Coverage counts saved glyph positions. Accuracy needs a reference transcription.")
        self.pages.delete(*self.pages.get_children())
        empty = PageCoverage("No output")
        for candidate in range(1, self.page_count + 1):
            entry = self.results.get(candidate, empty)
            self.pages.insert("", "end", iid=str(candidate),
                              values=(candidate, entry.counts.label, entry.scope))
        self.pages.selection_set(str(number))
        self.pages.focus(str(number))
        self.pages.see(str(number))
        self.show_selected()

    def show_selected(self):
        selected = self.pages.selection()
        if not selected:
            return
        number = int(selected[0])
        self.title.configure(text=f"PDF page {number}")
        entry = self.results.get(number, PageCoverage("No output"))
        counts = entry.counts
        summary = (f"{counts.label} identified   ·   {counts.model} Qwen4   ·   {counts.manual} manual"
                   if counts.total else entry.scope)
        self.summary.configure(text=summary)
        self.bar.configure(value=counts.percentage)
        scope = {
            "Pilot line only": "Sample covers the lowest handwritten line only.",
            "Review draft": "Line breaks and glyph positions are Qwen4 estimates.",
        }.get(entry.scope, "")
        if entry.error:
            scope = ("Full-page analysis needs review." if scope else "Analysis did not produce saved output.") + (
                f" {scope}" if scope else ""
            )
        self.scope.configure(text=scope)
        self.lines.delete(*self.lines.get_children())
        rows = list(enumerate(entry.lines, start=1))
        if self.read_upwards():
            rows.reverse()
        for line, coverage in rows:
            self.lines.insert("", "end", values=(
                line, coverage.label, coverage.model, coverage.manual, coverage.unidentified,
            ))

    def open_selected(self):
        selected = self.pages.selection()
        if selected:
            self.open_page(int(selected[0]))
