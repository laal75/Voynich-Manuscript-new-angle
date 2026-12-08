# Voynich Manuscript New Angle

A desktop viewer for reviewing the Voynich Manuscript page by page. It pairs the manuscript scan with a numbered glyph transcription and lets you draw, resize, and rearrange word crops.

## My reading hypothesis

I think the words in the Voynich Manuscript may be written in reverse and that each page may be meant to be read upwards. Start on the lowest line, read from right to left, and take the glyphs within each word from right to left too. Then move up one line and repeat until you reach the top of the page.

The viewer lets me explore this hypothesis on the same scan. **Read upwards** changes the line order in the transcription, and **Bottom to top** and **Flip all words** let me inspect the word crops in the proposed orientation. I can compare recurring words and glyph sequences across folios under different reading orders.

## Setup

The viewer uses Python 3, Tk, Poppler's `pdfinfo` and `pdftoppm`, and the DejaVu Sans fonts. On Debian or Ubuntu:

```sh
sudo apt install python3-tk python3-venv poppler-utils fonts-dejavu-core
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python view_transcription.py --page 4
```

The included PDF is the coordinate reference for all saved boxes. PDF page 4 corresponds to manuscript folio f1v.

## Review and transcription

- **Word boxes** opens the drawing and resizing controls. Orange marks new saved boxes, and dashed yellow marks additional VoynichDuctus candidates.
- **Scanned words** shows crops from saved boxes. **New boxes** shows orange saved additions and yellow candidates together. Each layout saves its own moves and flips.
- **Compare boxes** on PDF page 4 compares the saved boxes with Ductus annotations aligned to the same scan. [Open the example comparison](assistated/page-004-box-comparison.png).
- To run recognition, start LM Studio's local API at `http://127.0.0.1:1234` and load the vision model exposed as `qwen/qwen4-35b-a3b`. The viewer sends page and word recognition requests to that endpoint. Layout and review work with the model offline.

Viewer settings, corrections, boxes, and transcription output are saved under `qwen4_transcription/` by default. Launch with `--run PATH` to use a different local run directory.

## Optional sharper scans and Ductus candidates

The viewer uses the bundled PDF by default. For sharper scans and suggestions, download the six Voynich scan and coordinate ZIPs from the [pinned VoynichDuctus dataset directory](https://github.com/silveremartin-dev/VoynichDuctus/tree/a80246d078ccda8f0b43b7655e952b6c7b47f304/releases/dataset_zips). Keep them zipped and use the original filenames:

```sh
target=assistated/VoynichDuctus/releases/dataset_zips
upstream=https://raw.githubusercontent.com/silveremartin-dev/VoynichDuctus/a80246d078ccda8f0b43b7655e952b6c7b47f304/releases/dataset_zips
mkdir -p "$target"
for archive in voynich_scans_part01.zip voynich_scans_part02.zip \
               voynich_coords_part01.zip voynich_coords_part02.zip \
               voynich_coords_part03.zip voynich_coords_part04.zip; do
    curl --fail --location --retry 2 "$upstream/$archive" --output "$target/$archive" || exit 1
done
```

The scans originate from Yale's Beinecke Library (MS 408). Registration data maps the local Ductus photographs and boxes into the PDF coordinate frame. [VoynichDuctus](https://github.com/silveremartin-dev/VoynichDuctus) is the upstream source for the optional dataset.
