"""
Checks of the lists of split v2.1 against the dataset and the folder of the synthetic images made for the
split (<extra_dir>: train_synth, val_synth, control_synth), written apart from make_v2_1.py (nothing imported from it): exits
with 1 and names the offending files if any check fails.

  - every name is a row: train there or in <extra_dir>/train_synth, control in the folders train or val of the
    dataset, val there or in <extra_dir>/val_synth, control_synth in <extra_dir>/control_synth; test_clean and
    test_seen in test, together all of it, once;
  - every list has the names and the MD5 written in summary.json;
  - no name in two lists, no name twice in a list;
  - control.txt is the approved control set;
  - no group of related images (relations/groups.tsv) has members in two of train, val, control; the groups
    of test_seen touch train, those of test_clean do not;
  - no image bytes (SHA-1) in two lists, nor twice in train or in val;
  - in train and val no copy of an image whose copies have labels more than one pixel at 224 apart;
  - nothing of the control's groups but the control, nothing of its halo, in train or val;
  - no synthetic image of the old generator (the dataset's train and val_synth) in any list;
  - the images of excluded.tsv (beside the lists) in no list;
  - the synthetic images of <extra_dir>: rows, provenance.jsonl and names.txt name the same images; every
    image of train_synth is in train.txt and in no other list, with all its sources (the *_photo fields of
    provenance.jsonl) among the real images of train.txt; the same for val_synth and val.txt, and for
    control_synth in control_synth.txt with its sources in control.txt;
  - corner order (clockwise on screen, first corner = argmin(x + y) in normalised coordinates) of every
    document of train.txt and of every synthetic document of <extra_dir> in a list;
  - the dataset and <extra_dir> are those the lists were made from (summary.json: fingerprints of every row);
  - with --twice DIR: make_v2_1.py run twice (different PYTHONHASHSEED) writes the same lists, byte for byte;
  - with --variant LIST (repeatable; a training list of v2_1/variants: train.txt plus images of the other folders
    of <extra_dir>, e.g. train_subst, train_oldsynth): those folders are read too, and every name of every folder
    read is a row of one folder only; their rows, provenance.jsonl and names.txt name the same images; the list
    has every name of train.txt, no name twice, no name of the other lists, of the old generator or of
    excluded.tsv, no image with the bytes of one of the other lists or twice, no copy of an image whose copies
    have labels more than one pixel at 224 apart; every name is a row of the folders of train.txt or of those
    folders, every added name a row of those folders or a real image of the dataset's train/val folders whose
    group has no member in val.txt, control.txt or test_clean.txt (variant_control_halo.py); every document of
    the list is in the corner order; every added image of those folders has a scene_photo in provenance.jsonl and,
    if it has a document (not is_negative), a document_photo, every one named among the real images of train.txt
    (an empty synthetic scene has its scene and no donor); where its provenance also names the photo the
    old generator cited (scene_photo_original, document_photo_original), that photo is a real image of the
    dataset's train/val folders with the bytes (SHA-1) and the label (is_negative, the 8 corners exactly) of
    scene_photo / document_photo, and is neither in the halo of the control, nor in excluded.tsv, nor in a group
    with a member in val.txt, control.txt or test_clean.txt. An added image whose provenance names an
    external_source (a new real photo, e.g. a frame of a public video, not derived from train.txt) has no scene and
    no donor: it has a video and a document_id (an empty scene, with no document: the id of its photo at the source,
    source_id, instead), and its specimen (document_id: the same physical document in every
    video of it) is not in the excluded_documents.txt of its folder (document_id, reason: the specimens with a frame
    in the other lists; the folder must have one); like every name of the list, it has no bytes of an image of the
    other lists.

    python splits/check_v2_1.py <dataset_dir> <extra_dir> [--twice <scratch_dir>] [--variant <list> ...]
"""
import argparse
import collections
import gzip
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
LISTS = ("train", "val", "control", "control_synth", "test_clean", "test_seen")
# folder of <extra_dir> -> (the list its images are in, the list of its sources)
EXTRA = {"train_synth": ("train", "train"), "val_synth": ("val", "val"), "control_synth": ("control_synth", "control")}
FOLDERS = {"train": ("train", "val", "extra/train_synth"), "val": ("train", "val", "extra/val_synth"), "control": ("train", "val"),
           "control_synth": ("extra/control_synth",), "test_clean": ("test",), "test_seen": ("test",)}
CONTROL_MD5 = "7c9622339bea0ad1c423cb662b74a27e"      # control_set.txt as approved on 2026-12-11
CORNERS = [f"corner_{c}_{a}" for c in ("tl", "tr", "br", "bl") for a in ("x", "y")]
TOLERANCE = 1 / 224


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("dataset", type=Path)
    ap.add_argument("extra", type=Path, help="the folder of the synthetic images made for the split (train_synth, val_synth, control_synth)")
    ap.add_argument("--splits", type=Path, default=HERE / "v2_1")
    ap.add_argument("--twice", type=Path, default=None, help="scratch folder: regenerate twice and compare")
    ap.add_argument("--variant", type=Path, action="append", default=[],
                    help="a training list of v2_1/variants to check as well (repeatable)")
    args = ap.parse_args()
    problems = []

    def problem(text, names=()):
        names = sorted(names)
        problems.append(f"{text}: {len(names)}" + (f", e.g. {', '.join(map(str, names[:4]))}" if names else "") if names else text)

    raw = {k: (args.splits / f"{k}.txt").read_text() for k in LISTS}
    lists = {k: v.split() for k, v in raw.items()}
    where = collections.defaultdict(list)
    for k, names in lists.items():
        for n in names:
            where[n].append(k)
    twice = {n: ks for n, ks in where.items() if len(ks) > 1}
    if twice:
        problem("names in two lists or twice in a list", [f"{n} {ks}" for n, ks in twice.items()])
    if hashlib.md5(raw["control"].encode()).hexdigest() != CONTROL_MD5:
        problem("control.txt is not the approved control set")
    summary = json.loads((args.splits / "summary.json").read_text())
    for k in LISTS:
        written = summary["lists"].get(k, {})
        if len(lists[k]) != written.get("names"):
            problem(f"{k}.txt: {len(lists[k])} names, summary.json says {written.get('names')}")
        elif hashlib.md5(raw[k].encode()).hexdigest() != written.get("md5"):
            problem(f"{k}.txt: not the list of summary.json (MD5)")

    # ---------------------------------------------------------------- the dataset, one batch at a time
    folder_of, sha, neg, xy = {}, {}, {}, {}

    def read(root, folders, label):
        """Every row of the folders, one batch at a time; the fingerprint of the rows (folder as named in root)."""
        fp = []
        for folder in folders:
            for shard in sorted((root / folder).glob("*.parquet")):
                for b in pq.ParquetFile(shard).iter_batches(batch_size=250, columns=["filename", "is_negative", "image"] + CORNERS):
                    c = np.stack([b.column(k).to_numpy(zero_copy_only=False) for k in CORNERS], axis=1).astype(np.float64)
                    for i, (n, g, data) in enumerate(zip(b.column("filename").to_pylist(), b.column("is_negative").to_pylist(),
                                                         b.column("image").field("bytes").to_pylist())):
                        if n in folder_of:
                            problem(f"{n} is a row of {folder_of[n]} and of {label}{folder}")
                        folder_of[n], sha[n], neg[n], xy[n] = label + folder, hashlib.sha1(data).hexdigest(), bool(g), c[i]
                        fp.append(f"{folder}\t{n}\t{sha[n]}\t{int(g)}\t{' '.join(f'{v:.6f}' for v in c[i])}\n")
        return hashlib.sha256("".join(sorted(fp, key=lambda line: line.split("\t")[1])).encode()).hexdigest()

    fingerprint = read(args.dataset, ("train", "val", "val_synth", "test"), "")
    absent = [f for f in EXTRA if not (args.extra / f / "provenance.jsonl").is_file()]
    if absent:
        print(f"{args.extra} has no {', '.join(absent)} (with its provenance.jsonl)\n\nFAILED")
        sys.exit(1)
    extra_fingerprint = read(args.extra, tuple(EXTRA), "extra/")
    for what, got, key in (("dataset", fingerprint, "dataset_fingerprint_sha256"), (str(args.extra), extra_fingerprint, "extra_fingerprint_sha256")):
        if got != summary[key]:
            problem(f"{what}: fingerprint {got[:12]} is not that of the lists ({summary[key][:12]})")
    # the folders of the variants: every other subfolder of <extra_dir> with parquet shards (not in the fingerprint)
    variant_folders = sorted(p.name for p in args.extra.iterdir() if p.is_dir() and p.name not in EXTRA and any(p.glob("*.parquet"))) \
        if args.variant else []
    read(args.extra, variant_folders, "extra/")

    unknown = [n for n in where if n not in folder_of]
    if unknown:
        problem("names in no folder of the dataset or of the extra folder", unknown)
    for k, allowed in FOLDERS.items():
        bad = [f"{n} ({folder_of[n]})" for n in lists[k] if n in folder_of and folder_of[n] not in allowed]
        if bad:
            problem(f"{k}: names outside {'/'.join(allowed)}", bad)
    test = {n for n, f in folder_of.items() if f == "test"}
    if set(lists["test_clean"]) | set(lists["test_seen"]) != test:
        problem("test_clean + test_seen is not the test", test ^ (set(lists["test_clean"]) | set(lists["test_seen"])))

    # ---------------------------------------------------------------- groups
    group = {}
    with open(HERE / "relations" / "groups.tsv") as f:
        next(f)
        for line in f:
            _, n, g, _ = line.rstrip("\n").split("\t")
            group[n] = int(g)
    listed_in = collections.defaultdict(set)              # group -> lists among train, val, control
    for k in ("train", "val", "control"):
        for n in lists[k]:
            if n in group:
                listed_in[group[n]].add(k)
    split_groups = [f"group {g} {sorted(ks)}" for g, ks in listed_in.items() if len(ks) > 1]
    if split_groups:
        problem("groups split between lists", split_groups)
    train_groups = {g for g, ks in listed_in.items() if "train" in ks}
    if any(group[n] in train_groups for n in lists["test_clean"]):
        problem("test_clean images with a relative in train", [n for n in lists["test_clean"] if group[n] in train_groups])
    if any(group[n] not in train_groups for n in lists["test_seen"]):
        problem("test_seen images with no relative in train", [n for n in lists["test_seen"] if group[n] not in train_groups])

    # ---------------------------------------------------------------- bytes and labels
    sha_lists = collections.defaultdict(list)
    for k, names in lists.items():
        for n in names:
            if n in sha:
                sha_lists[sha[n]].append(k)
    cross = [f"{s[:10]} {ks}" for s, ks in sha_lists.items() if len(set(ks)) > 1]
    if cross:
        problem("same bytes in two lists", cross)
    repeated = [f"{s[:10]} {ks}" for s, ks in sha_lists.items() if ks.count("train") > 1 or ks.count("val") > 1]
    if repeated:
        problem("same bytes twice in train or val", repeated)
    copies = collections.defaultdict(list)
    for n, f in folder_of.items():
        if f in ("train", "val"):
            copies[sha[n]].append(n)
    conflict = set()
    for ks in copies.values():
        if len(ks) > 1 and (len({neg[n] for n in ks}) > 1 or np.abs(np.stack([xy[n] for n in ks]) - xy[ks[0]]).max() > TOLERANCE):
            conflict.update(ks)
    bad = [n for k in ("train", "val") for n in lists[k] if n in conflict]
    if bad:
        problem("copies with different labels in train or val", bad)

    # ---------------------------------------------------------------- control: groups and halo
    halo = collections.defaultdict(set)
    with gzip.open(HERE / "relations" / "halo.tsv.gz", "rt") as f:
        next(f)
        for line in f:
            a, b = line.rstrip("\n").split("\t")
            halo[a].add(b)
            halo[b].add(a)
    control_groups = {group[n] for n in lists["control"]}
    members = collections.defaultdict(list)
    for n, g in group.items():
        members[g].append(n)
    control_halo = {h for g in control_groups for n in members[g] for h in halo[n] if group[h] not in control_groups}
    bad = [n for k in ("train", "val") for n in lists[k] if n in control_halo]
    if bad:
        problem("halo of the control in train or val", bad)

    # ---------------------------------------------------------------- synthetics of the old generator, excluded images
    old_synthetic = {r["filename"] for r in map(json.loads, open(args.dataset / "provenance.jsonl")) if "scene_photo" in r}
    old = collections.defaultdict(list)
    for n in old_synthetic & set(where):
        for k in where[n]:
            old[k].append(n)
    for k, names in old.items():
        problem(f"synthetic images of the old generator (train and val_synth of the dataset) in {k}.txt", names)
    with open(args.splits / "excluded.tsv") as f:
        next(f)
        excluded = [line.split("\t")[0] for line in f if line.strip()]
    back = [f"{n} {where[n]}" for n in excluded if n in where]
    if back:
        problem("images of excluded.tsv in a list", back)
    if sorted(excluded) != sorted(summary.get("excluded", {})):
        problem("excluded.tsv is not the list of summary.json")

    # ---------------------------------------------------------------- synthetics of <extra_dir>
    extra_rows = {n for n, f in folder_of.items() if f.startswith("extra/")}
    for folder, (listed, home) in EXTRA.items():
        rows = {n for n, f in folder_of.items() if f == f"extra/{folder}"}
        xprov = {r["filename"]: r for r in map(json.loads, open(args.extra / folder / "provenance.jsonl"))}
        written = (args.extra / folder / "names.txt").read_text().split()
        if set(xprov) != rows or sorted(written) != sorted(rows):
            problem(f"{folder}: the rows, provenance.jsonl and names.txt of {args.extra} name different images",
                    rows ^ set(xprov) | rows ^ set(written))
        missing = rows - set(lists[listed])
        if missing:
            problem(f"new {folder} images missing from {listed}.txt", missing)
        for k in LISTS:
            elsewhere = rows & set(lists[k]) if k != listed else set()
            if elsewhere:
                problem(f"new {folder} images in {k}.txt", elsewhere)
        home_real = set(lists[home]) - extra_rows - old_synthetic
        no_source = [n for n in sorted(rows & set(xprov)) if not any(k.endswith("_photo") and v for k, v in xprov[n].items())]
        if no_source:
            problem(f"new {folder} images with no *_photo source in provenance.jsonl", no_source)
        outside = [f"{n} <- {v}" for n in sorted(rows & set(xprov)) for k, v in sorted(xprov[n].items())
                   if k.endswith("_photo") and v and v not in home_real]
        if outside:
            problem(f"new {folder} images with a source outside the real images of {home}.txt", outside)

    # ---------------------------------------------------------------- corner order
    def order_ok(n):
        q = xy[n].reshape(4, 2)
        area2 = sum(q[i, 0] * q[(i + 1) % 4, 1] - q[(i + 1) % 4, 0] * q[i, 1] for i in range(4))
        return int(np.argmin(q.sum(1))) == 0 and area2 > 0
    for k in LISTS:
        names = [n for n in lists[k] if n in folder_of and not neg[n] and (k == "train" or n in extra_rows)]
        bad = [n for n in names if not order_ok(n)]
        if bad:
            problem(f"{k}.txt: documents whose corners are not clockwise from argmin(x + y)", bad)

    # ---------------------------------------------------------------- variants of the training list
    vprov, vfolder = {}, {}
    for folder in variant_folders:
        rows = {n for n, f in folder_of.items() if f == f"extra/{folder}"}
        xprov = {r["filename"]: r for r in map(json.loads, open(args.extra / folder / "provenance.jsonl"))}
        written = (args.extra / folder / "names.txt").read_text().split()
        if set(xprov) != rows or sorted(written) != sorted(rows):
            problem(f"{folder}: the rows, provenance.jsonl and names.txt of {args.extra} name different images",
                    rows ^ set(xprov) | rows ^ set(written))
        vprov.update(xprov)
        vfolder.update({n: folder for n in xprov})
    # new real photos from an external source (e.g. frames of public videos): the folder lists beside its shards the
    # specimens it must not use (excluded_documents.txt: document_id, reason), those with a frame in the other lists
    excluded_documents = {}
    for folder in variant_folders:
        if any(r.get("external_source") for n, r in vprov.items() if vfolder[n] == folder):
            path = args.extra / folder / "excluded_documents.txt"
            if not path.is_file():
                problem(f"{folder}: external-source images and no excluded_documents.txt beside them")
                excluded_documents[folder] = set()
            else:
                excluded_documents[folder] = {line.split("\t")[0] for line in path.read_text().splitlines()[1:] if line.strip()}
    variant_rows = {n for n, f in folder_of.items() if f[len("extra/"):] in variant_folders}
    train_real = set(lists["train"]) - extra_rows - old_synthetic
    other_sha = {sha[n]: k for k in LISTS if k != "train" for n in lists[k] if n in sha}
    for path in args.variant:
        v = path.name
        names = path.read_text().split()
        counts = collections.Counter(names)
        if any(c > 1 for c in counts.values()):
            problem(f"{v}: names twice in the list", [n for n, c in counts.items() if c > 1])
        listed = set(names)
        if set(lists["train"]) - listed:
            problem(f"{v}: names of train.txt missing", set(lists["train"]) - listed)
        for k in LISTS:
            if k != "train" and listed & set(lists[k]):
                problem(f"{v}: names of {k}.txt", listed & set(lists[k]))
        if listed & old_synthetic:
            problem(f"synthetic images of the old generator (train and val_synth of the dataset) in {v}", listed & old_synthetic)
        if listed & set(excluded):
            problem(f"{v}: images of excluded.tsv", listed & set(excluded))
        if listed - set(folder_of):
            problem(f"{v}: names in no folder of the dataset or of {args.extra}", listed - set(folder_of))
        allowed = set(FOLDERS["train"]) | {f"extra/{f}" for f in variant_folders}
        outside = [f"{n} ({folder_of[n]})" for n in listed if n in folder_of and folder_of[n] not in allowed]
        if outside:
            problem(f"{v}: names outside {'/'.join(sorted(allowed))}", outside)
        added = listed - set(lists["train"])
        # real images of the dataset's train/val folders (e.g. the halo of the control, variant_control_halo.py)
        added_real = {n for n in added - variant_rows if folder_of.get(n) in ("train", "val") and n not in old_synthetic}
        if added - variant_rows - added_real:
            problem(f"{v}: added names that are neither rows of {'/'.join(variant_folders) or 'a variant folder'} of {args.extra} "
                    f"nor real images of the dataset's train/val folders", added - variant_rows - added_real)
        kept_apart = {group[n] for k in ("val", "control", "test_clean") for n in lists[k] if n in group}
        near = [n for n in added_real if group[n] in kept_apart]
        if near:
            problem(f"{v}: added real images whose group touches val.txt, control.txt or test_clean.txt", near)
        if listed & conflict:
            problem(f"{v}: copies with different labels", listed & conflict)
        same = [f"{n} = {k}.txt" for n in listed if n in sha and sha[n] in other_sha for k in [other_sha[sha[n]]]]
        if same:
            problem(f"{v}: images with the bytes of an image of another list", same)
        by_sha = collections.Counter(sha[n] for n in listed if n in sha)
        if any(c > 1 for c in by_sha.values()):
            problem(f"{v}: same bytes twice in the list", [n for n in listed if n in sha and by_sha[sha[n]] > 1])
        bad = [n for n in listed if n in folder_of and not neg[n] and not order_ok(n)]
        if bad:
            problem(f"{v}: documents whose corners are not clockwise from argmin(x + y)", bad)
        new = sorted(added & variant_rows & set(vprov))
        # new real photos of an external source: no scene, no donor; their video and specimen, the specimen not excluded
        external = [n for n in new if vprov[n].get("external_source")]
        # an empty scene (a photo with no document, e.g. a hard negative of a public collection) names its photo at the
        # source (source_id) instead: it has no video and no specimen
        no_video = [n for n in external if (not vprov[n].get("video") or vprov[n].get("document_id") is None)
                    and not (neg[n] and vprov[n].get("source_id"))]
        if no_video:
            problem(f"{v}: added external-source images without video or document_id (an empty scene: without source_id)", no_video)
        banned = [f"{n} <- {vprov[n]['video']} (specimen {vprov[n]['document_id']})" for n in external
                  if str(vprov[n].get("document_id")) in excluded_documents.get(vfolder[n], set())]
        if banned:
            problem(f"{v}: added external-source images of a specimen of excluded_documents.txt", banned)
        new = [n for n in new if not vprov[n].get("external_source")]
        # the scene always; the donor document only where there is a document (an empty scene has none)
        no_scene = [n for n in new if not vprov[n].get("scene_photo")]
        if no_scene:
            problem(f"{v}: added images without a scene_photo in provenance.jsonl", no_scene)
        no_document = [n for n in new if not neg[n] and not vprov[n].get("document_photo")]
        if no_document:
            problem(f"{v}: added documents without a document_photo in provenance.jsonl", no_document)
        outside = [f"{n} <- {vprov[n][k]}" for n in new for k in ("scene_photo", "document_photo")
                   if vprov[n].get(k) and vprov[n][k] not in train_real]
        if outside:
            problem(f"{v}: added images with a source outside the real images of train.txt", outside)
        # the names the old generator cited, when the source is another copy of them (*_photo_original)
        originals = [(n, k, vprov[n][f"{k}_original"]) for n in new for k in ("scene_photo", "document_photo")
                     if vprov[n].get(f"{k}_original")]

        def copy_of(o, s):
            return (folder_of.get(o) in ("train", "val") and o not in old_synthetic and s in sha and sha[o] == sha[s]
                    and neg[o] == neg[s] and np.array_equal(xy[o], xy[s], equal_nan=True))
        not_copy = [f"{n} <- {o}" for n, k, o in originals if not copy_of(o, vprov[n].get(k))]
        if not_copy:
            problem(f"{v}: added images whose *_photo_original is not a real photo with the bytes and the label of its *_photo",
                    not_copy)
        apart = [f"{n} <- {o}" for n, k, o in originals if o in control_halo or o in excluded or group.get(o) in kept_apart]
        if apart:
            problem(f"{v}: added images whose *_photo_original is in the halo of the control, in excluded.tsv or in a group "
                    f"that touches val.txt, control.txt or test_clean.txt", apart)

    # ---------------------------------------------------------------- the same lists from a second and third run
    if args.twice:
        for run, seed in (("a", "1"), ("b", "2")):
            out = args.twice / f"run_{run}"
            subprocess.run([sys.executable, str(HERE / "make_v2_1.py"), str(args.dataset), str(args.extra), "--out", str(out)],
                           check=True, stdout=subprocess.DEVNULL, env={**os.environ, "PYTHONHASHSEED": seed})
            for k in LISTS:
                if k != "control" and (out / f"{k}.txt").read_bytes() != raw[k].encode():
                    problem(f"run {run} of make_v2_1.py wrote another {k}.txt")

    sizes = ", ".join([f"{k} {len(v)}" for k, v in lists.items()] + [f"{p.name} {len(p.read_text().split())}" for p in args.variant])
    if problems:
        print("\n".join(problems))
        print(f"\nFAILED ({len(problems)} problems) - {sizes}")
        sys.exit(1)
    print(f"all checks passed - {sizes}; dataset {fingerprint[:16]}")


if __name__ == "__main__":
    main()
