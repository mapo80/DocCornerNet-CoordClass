"""Review sheets of the images of make_synthetic.py, written lot by lot (one output dir of the generator, e.g. one
--part of a run, at a time) so that the review by eye can start before the run ends.

The sheets are those of old_synthetic.py (render_sheet): 12 images per sheet (3 columns x 4 rows), each with a big
number (1-12), its name, the whole image with the label in thin green and a dot on the first corner, and a context
crop with no drawing. The names are those the images get once packed (pack_synthetic.packed_name), so the verdicts
of the review refer to the dataset rows. Only images with a document; in name order.

  usage: python review_sheets.py <synthetic_dir> <sheets_dir> <prefix>
  writes <sheets_dir>/foglio_NNN.jpg, numbered after the sheets already there, and adds them to
  <sheets_dir>/indice.json ({"foglio_NNN": [names]}). A lot whose images are already in the index is refused.
"""
import json, os, sys

from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from old_synthetic import JPEG_QUALITY, pages, render_sheet
from pack_synthetic import packed_name


def add_lot(syn_dir, sheets_dir, prefix):
    """Sheets of the images with a document of syn_dir, after those of indice.json. Returns the new sheet names."""
    with open(os.path.join(syn_dir, "labels.json")) as fh:
        labels = sorted((l for l in json.load(fh) if l["corners"] is not None), key=lambda l: l["file"])
    index_path = os.path.join(sheets_dir, "indice.json")
    index = {}
    if os.path.exists(index_path):
        with open(index_path) as fh:
            index = json.load(fh)
    named = [(packed_name(l["file"], prefix, False), l) for l in labels]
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
                items.append((i, n, im.convert("RGB"), l["corners"]))
        render_sheet(items).save(os.path.join(sheets_dir, sheet + ".jpg"), quality=JPEG_QUALITY)
        new[sheet] = names
    index.update(new)
    with open(index_path + ".part", "w") as fh:
        json.dump(index, fh, indent=1)
    os.replace(index_path + ".part", index_path)
    return list(new)


if __name__ == "__main__":
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    made = add_lot(*sys.argv[1:4])
    print(f"{len(made)} sheets ({made[0] if made else '-'} .. {made[-1] if made else '-'}) -> {sys.argv[2]}")
