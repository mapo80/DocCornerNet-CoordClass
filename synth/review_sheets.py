"""Review sheets of the images of make_synthetic.py, written lot by lot (one output dir of the generator, e.g. one
--part of a run, at a time) so that the review by eye can start before the run ends.

The sheets are those of old_synthetic.py (render_sheet): 12 images per sheet (3 columns x 4 rows), each with a big
number (1-12), its name, the whole image with the label in thin green and a dot on the first corner, and a context
crop with no drawing. The names are those the images get once packed (pack_synthetic.packed_name), so the verdicts
of the review refer to the dataset rows. Only images with a document; in name order. With --empty: only the images
with no document (packed as <prefix>empty_NNNNNN.jpg), each shown whole across the two panels of its cell.

  usage: python review_sheets.py <synthetic_dir> <sheets_dir> <prefix> [--empty]
  writes <sheets_dir>/foglio_NNN.jpg, numbered after the sheets already there, and adds them to
  <sheets_dir>/indice.json ({"foglio_NNN": [names]}). A lot whose images are already in the index is refused.
"""
import json, os, sys

from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from old_synthetic import COLUMNS, GAP, HEADER, PAD, PANEL, PER_SHEET, JPEG_QUALITY, pages, render_sheet
from pack_synthetic import packed_name


def render_empty_sheet(items):
    """items: [(number, filename, image)]: the sheet of render_sheet, each image whole in a box of both panels."""
    cell_w, cell_h = 2 * PANEL + GAP, HEADER + PANEL
    rows = (PER_SHEET + COLUMNS - 1) // COLUMNS
    sheet = Image.new("RGB", (COLUMNS * cell_w + (COLUMNS + 1) * PAD, rows * cell_h + (rows + 1) * PAD), (255, 255, 255))
    d = ImageDraw.Draw(sheet)
    big, small = ImageFont.load_default(size=38), ImageFont.load_default(size=15)
    for k, (number, filename, image) in enumerate(items):
        x = PAD + (k % COLUMNS) * (cell_w + PAD)
        y = PAD + (k // COLUMNS) * (cell_h + PAD)
        d.text((x, y + HEADER - 4), str(number), font=big, fill=(0, 0, 0), anchor="ls")
        d.text((x + 60, y + HEADER - 8), filename, font=small, fill=(80, 80, 80), anchor="ls")
        s = min(cell_w / image.width, PANEL / image.height)
        im = image.resize((max(1, round(image.width * s)), max(1, round(image.height * s))), Image.LANCZOS)
        box = Image.new("RGB", (cell_w, PANEL), (40, 40, 40))
        box.paste(im, ((cell_w - im.width) // 2, (PANEL - im.height) // 2))
        sheet.paste(box, (x, y + HEADER))
    return sheet


def add_lot(syn_dir, sheets_dir, prefix, empty=False):
    """Sheets of the images with a document of syn_dir (with empty: of those with none), after those of indice.json.
    Returns the new sheet names."""
    with open(os.path.join(syn_dir, "labels.json")) as fh:
        labels = sorted((l for l in json.load(fh) if (l["corners"] is None) == empty), key=lambda l: l["file"])
    index_path = os.path.join(sheets_dir, "indice.json")
    index = {}
    if os.path.exists(index_path):
        with open(index_path) as fh:
            index = json.load(fh)
    named = [(packed_name(l["file"], prefix, empty), l) for l in labels]
    seen = {n for names in index.values() for n in names}
    again = [n for n, _ in named if n in seen]
    if again:
        raise SystemExit(f"{len(again)} images of {syn_dir} already in {index_path}: {again[:3]}")
    first = len(index)
    by_name = dict(named)
    new = {}
    os.makedirs(sheets_dir, exist_ok=True)
    for k, names in enumerate(pages([n for n, _ in named]).values()):
        sheet = f"foglio_{first + k + 1:03d}"
        items = []
        for i, n in enumerate(names, 1):
            l = by_name[n]
            with Image.open(os.path.join(syn_dir, "images", l["file"])) as im:
                items.append((i, n, im.convert("RGB")) if empty else (i, n, im.convert("RGB"), l["corners"]))
        (render_empty_sheet(items) if empty else render_sheet(items)).save(os.path.join(sheets_dir, sheet + ".jpg"), quality=JPEG_QUALITY)
        new[sheet] = names
    index.update(new)
    with open(index_path + ".part", "w") as fh:
        json.dump(index, fh, indent=1)
    os.replace(index_path + ".part", index_path)
    return list(new)


if __name__ == "__main__":
    argv = [a for a in sys.argv[1:] if a != "--empty"]
    if len(argv) != 3:
        sys.exit(__doc__)
    made = add_lot(*argv, empty="--empty" in sys.argv[1:])
    print(f"{len(made)} sheets ({made[0] if made else '-'} .. {made[-1] if made else '-'}) -> {sys.argv[2]}")
