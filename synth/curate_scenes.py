"""
Groups the scene crops by look and applies a manual drop list.

Many scene crops show the same surface (one source = one desk photographed 150 times). Sampling scenes
uniformly would put thousands of small documents on that one desk. This step gives every scene a
"look" id (same source, similar colour and texture); make_synthetic.py then draws looks, not scenes.

It also removes two kinds of scene:
  - crops that are mostly a flat fill (black or grey bars added around the photo by the source dataset);
  - the scenes listed in the --drop file (one file name per line), chosen by eye: crops where
    a pasted document would not be believable (a face, the sky, a landscape) or that show part of
    another sheet of paper, which would be left without a label.

  usage: python curate_scenes.py <work_dir> [--drop <file>] [--sheets <dir>]
  reads  <work_dir>/sources.json, scenes/
  writes <work_dir>/sources.json (scenes get "look"; dropped scenes are removed, the original list
         is kept once in sources_all_scenes.json), and, with --sheets, numbered contact sheets
         ordered by look for reviewing the scenes by eye.
"""
import json
import os
import sys

import cv2
import numpy as np

work = sys.argv[1]
sheets = sys.argv[sys.argv.index("--sheets") + 1] if "--sheets" in sys.argv else None
THRESHOLD = 14.0        # distance below which two scenes of one source are the same look
FILL_SHARE = 0.35       # a crop with more than this share of one constant colour is padding, not a scene
PER_SHEET, COLS, CELL = 140, 10, 160

path = os.path.join(work, "sources.json")
backup = os.path.join(work, "sources_all_scenes.json")
src = json.load(open(path))
if not os.path.exists(backup) or all("look" not in e for e in src["scenes"]):      # fresh from extract_sources.py
    json.dump(src, open(backup, "w"))
all_scenes = json.load(open(backup))["scenes"]
drop_file = sys.argv[sys.argv.index("--drop") + 1] if "--drop" in sys.argv else None
drop = {l.strip() for l in open(drop_file) if l.strip() and not l.startswith("#")} if drop_file else set()
unknown = drop - {e["file"] for e in all_scenes}
if unknown:
    sys.exit(f"{drop_file} names files that are not scenes: {sorted(unknown)[:5]}")


def descriptor(img):
    """Colour and texture of the crop, insensitive to where things are in it."""
    lab = cv2.cvtColor(cv2.resize(img, (48, 48), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2LAB).astype(np.float32)
    L = lab[..., 0]
    texture = np.abs(L - cv2.GaussianBlur(L, (0, 0), 2)).mean()
    return np.array([0.5 * L.mean(), lab[..., 1].mean(), lab[..., 2].mean(), 0.5 * L.std(),
                     lab[..., 1].std(), lab[..., 2].std(), 3.0 * texture], np.float32)


def fill_share(img):
    """Share of the crop that is one constant colour with no noise at all: a drawn fill, not a photographed surface."""
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    f = g.astype(np.float32)
    flat = (cv2.blur(f * f, (5, 5)) - cv2.blur(f, (5, 5)) ** 2) < 0.4
    if not flat.any():
        return 0.0
    mode = int(np.bincount(g[flat], minlength=256).argmax())
    return float((flat & (np.abs(g.astype(np.int16) - mode) <= 2)).mean())


scenes = [e for e in all_scenes if e["file"] not in drop]
thumbs = {}
leaders = {}            # source -> list of (descriptor, look id)
n_looks = 0
for e in scenes:
    img = cv2.imread(os.path.join(work, "scenes", e["file"]))
    if fill_share(img) > FILL_SHARE:
        e["look"] = None
        continue
    thumbs[e["file"]] = img
    d = descriptor(img)
    best = min(leaders.get(e["source"], []), key=lambda t: float(np.linalg.norm(t[0] - d)), default=None)
    if best is not None and float(np.linalg.norm(best[0] - d)) < THRESHOLD:
        e["look"] = best[1]
    else:
        e["look"] = n_looks
        leaders.setdefault(e["source"], []).append((d, n_looks))
        n_looks += 1

n_flat = sum(e["look"] is None for e in scenes)
scenes = [e for e in scenes if e["look"] is not None]
src["scenes"] = scenes
json.dump(src, open(path, "w"))
sizes = np.bincount([e["look"] for e in scenes])
print(f"{len(scenes)} scenes kept ({len(all_scenes) - len(scenes) - n_flat} dropped by hand, {n_flat} flat fills), {n_looks} looks; "
      f"largest look {sizes.max()} scenes, {int((sizes == 1).sum())} looks with one scene")

if sheets:
    os.makedirs(sheets, exist_ok=True)
    ordered = sorted(scenes, key=lambda e: (e["source"], e["look"]))
    index = []
    for s in range(0, len(ordered), PER_SHEET):
        part = ordered[s:s + PER_SHEET]
        rows = (len(part) + COLS - 1) // COLS
        sheet = np.full((rows * CELL, COLS * CELL, 3), 30, np.uint8)
        for i, e in enumerate(part):
            img = thumbs[e["file"]]
            k = (CELL - 6) / max(img.shape[:2])
            t = cv2.resize(img, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
            y, x = (i // COLS) * CELL + 3, (i % COLS) * CELL + 3
            sheet[y:y + t.shape[0], x:x + t.shape[1]] = t
            cv2.putText(sheet, str(s + i), (x + 2, y + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3)
            cv2.putText(sheet, str(s + i), (x + 2, y + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
            index.append(dict(n=s + i, file=e["file"], source=e["source"], look=e["look"]))
        cv2.imwrite(os.path.join(sheets, f"scenes_{s // PER_SHEET:02d}.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])
    json.dump(index, open(os.path.join(sheets, "index.json"), "w"))
    print(f"{(len(ordered) + PER_SHEET - 1) // PER_SHEET} sheets -> {sheets}")
