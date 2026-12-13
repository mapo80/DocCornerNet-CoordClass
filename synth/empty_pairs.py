"""Images with no document that are the window of a packed image with a document, without its document: the same
scene photo, the same window, cut and reduced as make_synthetic.py cut it (cut_window), encoded with the same JPEG
quality; nothing pasted. A pair "same window with and without a document" tells the model that the window the
generator cuts is no sign of a document.

The images with a document are drawn among the lines of <packed_split>/provenance.jsonl (pose anywhere) named in
<names.txt> (e.g. the training list: only those kept by the review), scene photo by scene photo as make_synthetic.py
draws them (SceneDraw: the least used scene source first, then its least used photo), each scene photo once, a
scene source at most ANYWHERE_SHARE of the images; then one image of that photo at random. The scene photo must be
in <work_dir>/sources.json with the size the provenance recorded (scene_size): the window is then the same pixels.

  usage: python empty_pairs.py <work_dir> <packed_split> <names.txt> <out_dir> <n_images> [seed] [--first_index N]
  writes <out_dir>/images/syn_NNNNNN.jpg (N = first_index + i) and labels.json in the format of make_synthetic.py
  (corners None), each with paired_with = the name of the packed image; pack_synthetic.py packs it.
Same inputs and seed -> the same files, byte for byte.
"""
import collections, json, os, sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import make_synthetic as ms


def main(argv):
    args = list(argv)
    first_index = 0
    if "--first_index" in args:
        i = args.index("--first_index"); first_index = int(args[i + 1]); del args[i:i + 2]
    if len(args) not in (5, 6):
        sys.exit(__doc__)
    work, packed, names_txt, out_dir, n = args[:4] + [int(args[4])]
    rng = np.random.default_rng(int(args[5]) if len(args) > 5 else 20261213)
    allowed = {l.strip() for l in open(names_txt) if l.strip()}
    scenes = {sc["photo"]: sc for sc in json.load(open(os.path.join(work, "sources.json")))["scenes"]}
    with open(os.path.join(packed, "provenance.jsonl")) as fh:
        prov = [p for p in map(json.loads, fh) if p["filename"] in allowed and p["label"] == "synthetic_exact"]
    by_photo = collections.defaultdict(list)
    skipped = collections.Counter()
    for p in prov:
        sc = scenes.get(p["scene_photo"])
        if p.get("pose_mode") != "anywhere":
            skipped["not pose anywhere"] += 1
        elif sc is None:
            skipped["scene photo not in sources.json"] += 1
        elif [sc["width"], sc["height"]] != p["scene_size"]:
            skipped["scene photo of another size"] += 1
        else:
            by_photo[p["scene_photo"]].append(p)
    photos = sorted(by_photo)
    entries = [scenes[ph] for ph in photos]
    draw = ms.SceneDraw(entries, 1, int(np.ceil(ms.ANYWHERE_SHARE * n)), rng)
    os.makedirs(os.path.join(out_dir, "images"), exist_ok=True)
    labels = []
    while len(labels) < n:
        i = draw.pick(range(len(entries)))
        if i is None:
            print(f"no scene photo left after {len(labels)} images", flush=True)
            break
        draw.used(i)
        cands = sorted(by_photo[photos[i]], key=lambda p: p["filename"])
        p = cands[int(rng.integers(len(cands)))]
        sc = entries[i]
        img = cv2.imread(os.path.join(work, "scenes", sc["file"]))
        out, _, _ = ms.cut_window(img, p["scene_window"])
        if [out.shape[1], out.shape[0]] != [p["width"], p["height"]]:
            sys.exit(f"{p['filename']}: the window cut now is {out.shape[1]} x {out.shape[0]}, packed {p['width']} x {p['height']}")
        name = f"syn_{first_index + len(labels):06d}.jpg"
        ok, enc = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, int(p["jpeg_quality"])])
        with open(os.path.join(out_dir, "images", name), "wb") as fh:
            fh.write(enc.tobytes())
        labels.append(dict(file=name, corners=None, width=p["width"], height=p["height"], jpeg_quality=p["jpeg_quality"],
                           pose_mode="anywhere", scene_scale=bool(sc.get("ref")), area=None, scene=sc["photo"], scene_file=sc["file"],
                           scene_source=sc["source"], window=[int(v) for v in p["scene_window"]], scene_size=[sc["width"], sc["height"]],
                           scene_ref=None if not sc.get("ref") else sc["ref"]["name"], document=None, document_source=None,
                           document_format=None, document_group=None, document_edge=None, paired_with=p["filename"]))
    json.dump(labels, open(os.path.join(out_dir, "labels.json"), "w"), indent=0)
    print(f"{len(labels)} images with no document, each the window of a packed image -> {out_dir}; {len(photos)} scene photos "
          f"could give one ({len(prov)} images of the list); not usable: {dict(skipped)}; scene sources: "
          f"{dict(collections.Counter(l['scene_source'] for l in labels).most_common())}")


if __name__ == "__main__":
    main(sys.argv[1:])
