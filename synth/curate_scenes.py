"""
Applies the drop list chosen by eye to the scene photos, and draws the sheets to choose it.

A scene photo is dropped when a pasted document would not be believable there or the label would be wrong:
another document, sheet, card, notebook or screen with text visible outside the reference document (it would be
left without a label); a face; the sky or a landscape; the camera app's text printed over the photo; and, for a
photo with a scale, a reference document that does not lie on the surface (held in the hand, lifted, curled):
its plane is not the plane of the table.

  usage: python curate_scenes.py <work_dir> [--drop <file>] [--sheets <dir>]
  reads  <work_dir>/sources.json, scenes/
  writes <work_dir>/sources.json without the dropped photos (the full list is kept once in sources_all_scenes.json)
         and, with --sheets, numbered contact sheets (by source): the reference document in red, the zone a window
         may not enter darkened, the cells where a document may lie (free, flat, on the reference's surface) in green.
"""
import json, os, sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import make_synthetic as ms

work = sys.argv[1]
sheets = sys.argv[sys.argv.index("--sheets") + 1] if "--sheets" in sys.argv else None
PER_SHEET, COLS, CELL = 30, 6, 330

path, backup = os.path.join(work, "sources.json"), os.path.join(work, "sources_all_scenes.json")
src = json.load(open(path))
if not os.path.exists(backup):
    json.dump(src, open(backup, "w"))
all_scenes = json.load(open(backup))["scenes"]
drop_file = sys.argv[sys.argv.index("--drop") + 1] if "--drop" in sys.argv else None
drop = {l.strip() for l in open(drop_file) if l.strip() and not l.startswith("#")} if drop_file else set()
unknown = drop - {e["photo"] for e in all_scenes}
if unknown:
    print(f"note: {len(unknown)} names of {drop_file} are not scenes of this work dir (e.g. {sorted(unknown)[:3]})")
scenes = [e for e in all_scenes if e["photo"] not in drop]
src["scenes"] = scenes
json.dump(src, open(path, "w"))
print(f"{len(scenes)} scene photos kept ({len(all_scenes) - len(scenes)} dropped by hand), "
      f"{sum(bool(e['ref']) for e in scenes)} with a scale")

if sheets:
    os.makedirs(sheets, exist_ok=True)
    ordered = sorted(scenes, key=lambda e: (e["ref"] is None, e["source"], e["photo"]))
    index = []
    for s in range(0, len(ordered), PER_SHEET):
        part = ordered[s:s + PER_SHEET]
        sheet = np.full(((len(part) + COLS - 1) // COLS * CELL, COLS * CELL, 3), 30, np.uint8)
        for i, e in enumerate(part):
            geo = ms.scene_geometry(e)
            img = cv2.imread(os.path.join(work, "scenes", e["file"]))
            k = (CELL - 6) / max(img.shape[:2])
            t = cv2.resize(img, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
            up = lambda m: cv2.resize(m.astype(np.uint8), (t.shape[1], t.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
            t[up(geo["forbid"])] = (t[up(geo["forbid"])] * 0.45).astype(np.uint8)
            if e["ref"]:
                busy = ms.busy_cells(img, geo["gw"], geo["gh"])
                surf = up(ms.surface_cells(busy, geo["forbid"]))
                t[surf] = (0.7 * t[surf] + [0, 60, 0]).clip(0, 255).astype(np.uint8)
            q = ms.canonical(e["label"]) * [t.shape[1], t.shape[0]]
            cv2.polylines(t, [np.round(q).astype(np.int32)], True, (40, 40, 230), 2, cv2.LINE_AA)
            y, x = (i // COLS) * CELL + 3, (i % COLS) * CELL + 3
            sheet[y:y + t.shape[0], x:x + t.shape[1]] = t
            tag = f"{s + i} {e['source'][:18]}" + (f" {e['ref']['name']}" if e["ref"] else " vuota")
            cv2.putText(sheet, tag, (x + 2, y + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 3)
            cv2.putText(sheet, tag, (x + 2, y + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 255, 255), 1)
            index.append(dict(n=s + i, photo=e["photo"], source=e["source"], ref=e["ref"]["name"] if e["ref"] else None))
        cv2.imwrite(os.path.join(sheets, f"scenes_{s // PER_SHEET:03d}.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])
    json.dump(index, open(os.path.join(sheets, "index.json"), "w"))
    print(f"{(len(ordered) + PER_SHEET - 1) // PER_SHEET} sheets -> {sheets}")
