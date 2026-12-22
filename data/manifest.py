"""
Manifests of the name lists the trainings and the bench read: what every name of a list is, byte for byte, so that the dataset
of any run can be rebuilt and checked (data/prepara_dataset.py, DATASET.md).

A manifest (data/manifests/<id>.tsv) is a tab-separated text file, one row per name in the order of the list, with a header:

  name  folder  sha256  is_negative  tl_x  tl_y  tr_x  tr_y  br_x  br_y  bl_x  bl_y

  folder       where the row is read from: a folder of the dataset (train, val, val_synth, test, test_reviewed) or
               extra/<subfolder> of the extra folder (DocCornerDataset_v2_1_extra); data/sources.json says where each comes from
  sha256       SHA-256 of the image bytes as they are in the parquet (column image, field bytes)
  is_negative  0 or 1
  the corners  the float32 of the parquet, written as the shortest decimal that reads back to the same float32 (no document: nan)

A training list resolves its names as train_fast.read_name_lists does: the first of the folders train, val, validation, val_synth of
the dataset and then of the subfolders of the extra folder, in name order, that has the row ("training"). A set of the bench names
its folders (evaluate_run.py: test_clean in test, control in train). A name that is a row of two folders is accepted only if the two
rows are the same (bytes and label), as train_fast.py requires.

data/manifests/index.json lists the manifests: the file the names come from and its SHA-256, the rows by folder, the SHA-256 of the
manifest file (the fingerprint of the set: rows are written in one way only, so equal data give an equal file), and the runs of
<runs dir> whose config.json names that list (run.data.lists.*.sha256).

    python data/manifest.py write <dataset_dir> <extra_dir> [--only <id> ...] [--runs <runs dir>]   # builds the manifests from a copy
    python data/manifest.py check <dataset_dir> <extra_dir> [--only <id> ...]                       # the copy against the manifests

`check` stops at the first difference and names it. Each folder is read once, 250 rows at a time; the fields of its rows stay in
memory (all the folders of the dataset: about 1 GB, 30 s on the Mac).
"""
import argparse
import collections
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
MANIFESTS = HERE / "manifests"
INDEX = MANIFESTS / "index.json"
SOURCES = HERE / "sources.json"
CORNERS = [f"corner_{c}_{a}" for c in ("tl", "tr", "br", "bl") for a in ("x", "y")]
HEADER = ["name", "folder", "sha256", "is_negative"] + [c[len("corner_"):] for c in CORNERS]
EXTRA = "extra/"
# train_fast.LIST_FOLDERS: the folders of the dataset a training list reads, in this order, before the subfolders of --extra_data
# (test_prepara_dataset.py checks that the two agree).
TRAINING_FOLDERS = ("train", "val", "validation", "val_synth")

# The sets: id -> (the file of the repository that holds the names, or None for every row of a folder; "training" or the folders).
# The ids are the paths of the manifests under data/manifests/, without .tsv.
SETS = {
    # the lists of the trainings (splits/v2_1/README.md, crit28/README.md, crit28_valdocs/README.md, variants/README.md)
    "v2_1/train": ("splits/v2_1/train.txt", "training"),
    "v2_1/val": ("splits/v2_1/val.txt", "training"),
    "v2_1/crit28/train": ("splits/v2_1/crit28/train.txt", "training"),
    "v2_1/crit28/val": ("splits/v2_1/crit28/val.txt", "training"),
    "v2_1/crit28_valdocs/train": ("splits/v2_1/crit28_valdocs/train.txt", "training"),
    "v2_1/crit28_valdocs/val": ("splits/v2_1/crit28_valdocs/val.txt", "training"),
    "v2_1/variants/train_subst_oldsynth": ("splits/v2_1/variants/train_subst_oldsynth.txt", "training"),
    "v2_1/variants/train_subst_oldsynth_tutti": ("splits/v2_1/variants/train_subst_oldsynth_tutti.txt", "training"),
    "v2_1/variants/train_subst_oldsynth_smallsynth": ("splits/v2_1/variants/train_subst_oldsynth_smallsynth.txt", "training"),
    "v2_1/variants/train_subst_oldsynth_smallsynth_oldsynth2": ("splits/v2_1/variants/train_subst_oldsynth_smallsynth_oldsynth2.txt",
                                                                "training"),
    "v2_1/variants/train_extra_empty": ("splits/v2_1/variants/train_extra_empty.txt", "training"),
    "v2_1/variants/train_mask_midvhand": ("splits/v2_1/variants/train_mask_midvhand.txt", "training"),
    "v2_1/variants/train_midvholo": ("splits/v2_1/variants/train_midvholo.txt", "training"),
    "v2_1/variants/train_holo_hardneg": ("splits/v2_1/variants/train_holo_hardneg.txt", "training"),
    "v2_1/variants/train_superfici": ("splits/v2_1/variants/train_superfici.txt", "training"),
    # the sets of the bench (tools/model-eval/evaluate_run.py of the application repository)
    "v2_1/test_clean": ("splits/v2_1/test_clean.txt", ("test",)),
    "v2_1/test_seen": ("splits/v2_1/test_seen.txt", ("test",)),
    "v2_1/control": ("splits/v2_1/control.txt", ("train",)),
    "v2_1/control_synth": ("splits/v2_1/control_synth.txt", (EXTRA + "control_synth",)),
    # whole folders: the trainings before the lists (--train_split train --val_split validation), the sets test and test_reviewed
    # of the bench, and val_synth
    "folders/train": (None, ("train",)),
    "folders/val": (None, ("val",)),
    "folders/test": (None, ("test",)),
    "folders/test_reviewed": (None, ("test_reviewed",)),
    "folders/val_synth": (None, ("val_synth",)),            # read by no list; part of the dataset (check_v2_1.py reads it)
}


class Mismatch(Exception):
    """A copy that is not the one of the manifest: the message names the set, the name and what differs."""


# ---------------------------------------------------------------------------------------------------------------- rows


def corner_text(value) -> str:
    """A float32 corner as written in a manifest: the shortest decimal that reads back to the same float32; nan for no value."""
    v = np.float32(value)
    if math.isnan(v):
        return "nan"
    return np.format_float_positional(v, unique=True, trim="-")


def row_fields(sha256, negative, corners):
    """The columns of a manifest row after name and folder, as text."""
    return [sha256, "1" if negative else "0"] + [corner_text(c) for c in corners]


def folder_path(folder, dataset, extra):
    """The directory of a folder id: <dataset>/<folder>, or <extra>/<subfolder> for extra/<subfolder>."""
    return Path(extra) / folder[len(EXTRA):] if folder.startswith(EXTRA) else Path(dataset) / folder


def iter_rows(directory, wanted=None):
    """(name, sha256 of the image bytes, is_negative, 8 float32 corners) of every row of the shards of `directory`, in shard and row
    order; with `wanted`, only those names (the image bytes of the others are read but not hashed). 250 rows at a time."""
    for shard in sorted(Path(directory).glob("*.parquet")):
        for batch in pq.ParquetFile(shard).iter_batches(batch_size=250, columns=["filename", "image", "is_negative", *CORNERS]):
            names = batch.column("filename").to_pylist()
            keep = [i for i, n in enumerate(names) if wanted is None or n in wanted]
            if not keep:
                continue
            images = batch.column("image").field("bytes")
            negative = batch.column("is_negative").to_pylist()
            corners = np.stack([batch.column(c).to_numpy(zero_copy_only=False) for c in CORNERS], axis=1).astype(np.float32)
            for i in keep:
                yield names[i], hashlib.sha256(images[i].as_py()).hexdigest(), bool(negative[i]), corners[i]


def iter_names(directory):
    """The file names of the rows of `directory`, in shard and row order (only that column is read)."""
    for shard in sorted(Path(directory).glob("*.parquet")):
        yield from pq.read_table(shard, columns=["filename"]).column("filename").to_pylist()


def has_shards(directory):
    return Path(directory).is_dir() and any(Path(directory).glob("*.parquet"))


def training_folders(dataset, extra):
    """The folder ids a training list reads, in train_fast's order (list_folders): those of the dataset that exist, then every
    subfolder of the extra folder that holds parquet shards, in name order."""
    folders = [f for f in TRAINING_FOLDERS if (Path(dataset) / f).is_dir()]
    if extra is not None and Path(extra).is_dir():
        folders += [EXTRA + p.name for p in sorted(Path(extra).iterdir()) if p.is_dir() and has_shards(p)]
    return folders


def set_names(set_id, dataset=None, extra=None, repo=REPO):
    """The names of a set in their order: the lines of its list file, or every row of its folder."""
    source, resolve = SETS[set_id]
    if source is not None:
        return [line.strip() for line in (Path(repo) / source).read_text().splitlines() if line.strip()]
    return list(iter_names(folder_path(resolve[0], dataset, extra)))


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class Catalog:
    """The rows of the folders of a copy, each folder read once and kept: folder -> {name: fields after the folder}. A name that is
    a row twice in one folder with different contents is remembered in `conflicts` (folder -> names).
    equivalent: {folder: {sha256 read: sha256 of the manifest}} for images rebuilt with other bytes and found to be the same image
    (midvholo/rebuild.compare): they are read as the manifest's, and counted in `substituted` (folder -> rows)."""

    def __init__(self, dataset, extra, progress=None, equivalent=None):
        self.dataset, self.extra, self.progress = dataset, extra, progress
        self.equivalent = equivalent or {}
        self.conflicts, self.substituted = {}, {}
        self._rows = {}

    def rows(self, folder):
        if folder not in self._rows:
            directory = folder_path(folder, self.dataset, self.extra)
            if not has_shards(directory):
                raise Mismatch(f"no parquet shards in {directory} (folder {folder})")
            rows = {}
            swap = self.equivalent.get(folder, {})
            for name, sha, negative, corners in iter_rows(directory):
                if sha in swap:
                    sha = swap[sha]
                    self.substituted[folder] = self.substituted.get(folder, 0) + 1
                fields = row_fields(sha, negative, corners)
                if name in rows and rows[name] != fields:
                    self.conflicts.setdefault(folder, set()).add(name)
                rows.setdefault(name, fields)
            self._rows[folder] = rows
            if self.progress:
                self.progress(f"  read {folder}: {len(rows)} rows ({directory})")
        return self._rows[folder]


# ---------------------------------------------------------------------------------------------------------------- write


def build(set_id, catalog, repo=REPO):
    """The manifest of a set read from a copy (catalog): (lines of the manifest, header included; rows by folder). Fails (Mismatch)
    on a name that is a row of no folder, or of two folders with different contents, or twice in the list."""
    source, resolve = SETS[set_id]
    names = set_names(set_id, catalog.dataset, catalog.extra, repo)
    twice = [n for n, c in collections.Counter(names).items() if c > 1]
    if twice:
        raise Mismatch(f"{set_id}: names listed more than once: {', '.join(sorted(twice)[:5])}")
    folders = training_folders(catalog.dataset, catalog.extra) if resolve == "training" else list(resolve)
    wanted = set(names)
    rows = {}                                               # name -> (folder, fields) of the first folder that has it
    for folder in folders:
        here = catalog.rows(folder)
        doubled = sorted(catalog.conflicts.get(folder, set()) & wanted)
        if doubled:
            raise Mismatch(f"{set_id}: rows twice in {folder} with different contents: {', '.join(doubled[:5])}")
        for name in wanted & here.keys():
            if name not in rows:
                rows[name] = (folder, here[name])
            elif rows[name][1] != here[name]:
                raise Mismatch(f"{set_id}: {name} is a row of {rows[name][0]} and of {folder} with different contents")
    missing = [n for n in names if n not in rows]
    if missing:
        raise Mismatch(f"{set_id}: {len(missing)} names are rows of none of {', '.join(folders)}: {', '.join(missing[:5])}")
    lines = ["\t".join(HEADER)] + ["\t".join([n, rows[n][0], *rows[n][1]]) for n in names]
    return lines, dict(collections.Counter(rows[n][0] for n in names))


def runs_of(runs_dir):
    """{run folder relative to runs_dir: {"train": (list sha256, path), "val": ...}} from the config.json of every run (run.data.lists);
    a run of whole folders (--train_split) gets {"train_split": ..., "val_split": ...}."""
    found = {}
    for config in sorted(Path(runs_dir).rglob("config.json")):
        try:
            c = json.loads(config.read_text())
        except (OSError, ValueError):
            continue
        if "run" not in c and "train_split" not in c:
            continue
        lists = ((c.get("run") or {}).get("data") or {}).get("lists") or {}
        run = str(config.parent.relative_to(runs_dir))
        if lists:
            found[run] = {k: (v.get("sha256"), v.get("path") or "") for k, v in lists.items()}
        elif c.get("train_split"):
            found[run] = {"train_split": c.get("train_split"), "val_split": c.get("val_split")}
    return found


def manifest_of(index, sha, path=""):
    """The set whose list file has this SHA-256 (as a run records it: run.data.lists.*.sha256), or None. Two lists may have the same
    names (crit28/val.txt and crit28_valdocs/val.txt): then the one whose file has the path the run recorded, else the first."""
    same = [k for k, e in index["manifests"].items() if e.get("names_sha256") == sha]
    named = [k for k in same if SETS.get(k, (None,))[0] and str(path).endswith("/" + SETS[k][0])]
    return (named or same or [None])[0]


def write(dataset, extra, only=None, runs_dir=None, repo=REPO, manifests=MANIFESTS):
    """Writes the manifests of `only` (default: every set) and their entries of index.json; with runs_dir, the runs of each list."""
    index_path = Path(manifests) / "index.json"
    index = json.loads(index_path.read_text()) if index_path.exists() else {}
    index.setdefault("format", 1)
    entries = index.setdefault("manifests", {})
    catalog = Catalog(dataset, extra, progress=print)
    for set_id in only or SETS:
        source, resolve = SETS[set_id]
        lines, by_folder = build(set_id, catalog, repo)
        out = Path(manifests) / f"{set_id}.tsv"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text("\n".join(lines) + "\n")
        entries[set_id] = {"names_from": source or f"every row of the folder {resolve[0]}",
                           "names_sha256": file_sha256(Path(repo) / source) if source else None,
                           "resolve": resolve if resolve == "training" else list(resolve),
                           "rows": len(lines) - 1, "folders": dict(sorted(by_folder.items())),
                           "manifest": f"{set_id}.tsv", "manifest_sha256": file_sha256(out)}
        print(f"{set_id}: {len(lines) - 1} rows, {', '.join(f'{k} {v}' for k, v in sorted(by_folder.items()))}", flush=True)
    index["manifests"] = dict(sorted(entries.items()))
    if runs_dir is not None:
        runs = {}
        for run, lists in runs_of(runs_dir).items():
            if "train_split" in lists:
                runs[run] = {"train": "folders/train" if lists["train_split"] == "train" else None,
                             "val": "folders/val" if lists["val_split"] in ("val", "validation") else None}
            else:
                runs[run] = {role: manifest_of(index, sha, path) or f"no manifest: the list {path} (sha256 {sha})"
                             for role, (sha, path) in sorted(lists.items())}
        index["runs"] = dict(sorted(runs.items()))
    index_path.write_text(json.dumps(index, indent=1, ensure_ascii=False) + "\n")


# ---------------------------------------------------------------------------------------------------------------- check


def read_manifest(set_id, manifests=MANIFESTS):
    """The rows of a manifest: [(name, folder, fields after the folder)], in list order."""
    lines = (Path(manifests) / f"{set_id}.tsv").read_text().splitlines()
    if lines[0].split("\t") != HEADER:
        raise Mismatch(f"{set_id}: the manifest has not the columns {' '.join(HEADER)}")
    rows = []
    for line in lines[1:]:
        f = line.split("\t")
        rows.append((f[0], f[1], f[2:]))
    return rows


def describe(fields, got):
    """What differs between the fields of a manifest row and those read."""
    names = HEADER[2:]
    return "; ".join(f"{k} {g} instead of {w}" for k, w, g in zip(names, fields, got) if w != g)


def check(set_id, catalog, repo=REPO, manifests=MANIFESTS, index=None):
    """Checks a copy (catalog) against the manifest of a set; raises Mismatch at the first difference, in the order of the list.
    Returns the rows by folder. Checked: the manifest file is the one of index.json; the list file is the one it was written from
    (names, order and SHA-256); every name is a row of its folder with the same image bytes (SHA-256), negative flag and corners,
    and is not a row twice in that folder with other contents; for a training list, no folder that the training reads before its
    own has the name with other contents (train_fast.read_name_lists would refuse it)."""
    index = index if index is not None else json.loads((Path(manifests) / "index.json").read_text())
    entry = index["manifests"].get(set_id)
    if entry is None:
        raise Mismatch(f"{set_id}: no manifest in index.json")
    if file_sha256(Path(manifests) / entry["manifest"]) != entry["manifest_sha256"]:
        raise Mismatch(f"{set_id}: the file {entry['manifest']} is not the one of index.json (sha256): it was changed by hand")
    rows = read_manifest(set_id, manifests)
    source, resolve = SETS[set_id]
    if source is not None:
        names = set_names(set_id, repo=repo)
        if file_sha256(Path(repo) / source) != entry["names_sha256"] or names != [r[0] for r in rows]:
            raise Mismatch(f"{set_id}: {source} is not the list the manifest was written from (sha256 {entry['names_sha256'][:12]}): "
                           "rebuild the manifest (data/manifest.py write) if the list changed on purpose")
    order = training_folders(catalog.dataset, catalog.extra) if resolve == "training" else []
    for name, folder, fields in rows:
        here = catalog.rows(folder)
        if name not in here:
            raise Mismatch(f"{set_id}: {name} is not a row of {folder_path(folder, catalog.dataset, catalog.extra)} ({folder})")
        if here[name] != fields:
            raise Mismatch(f"{set_id}: {name} ({folder}): {describe(fields, here[name])}")
        if name in catalog.conflicts.get(folder, ()):
            raise Mismatch(f"{set_id}: {name} is a row twice in {folder} with different contents")
        if resolve == "training":
            if folder not in order:
                raise Mismatch(f"{set_id}: {name}: its folder {folder} is not among those a training reads ({', '.join(order)})")
            for before in order[:order.index(folder)]:
                other = catalog.rows(before).get(name)
                if other is not None and other != fields:
                    raise Mismatch(f"{set_id}: {name} is also a row of {before}, which the training reads before {folder}, "
                                   f"with other contents: {describe(fields, other)}")
    return dict(collections.Counter(folder for _, folder, _ in rows))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("action", choices=("write", "check"))
    ap.add_argument("dataset", type=Path, help="DocCornerDataset (folders train, val, val_synth, test, test_reviewed)")
    ap.add_argument("extra", type=Path, help="DocCornerDataset_v2_1_extra")
    ap.add_argument("--only", nargs="+", choices=sorted(SETS), help="these sets only (default: all)")
    ap.add_argument("--runs", type=Path, help="write: the folder of the runs, to record which runs read each list")
    args = ap.parse_args()
    if args.action == "write":
        write(args.dataset, args.extra, args.only, args.runs)
        return
    catalog = Catalog(args.dataset, args.extra, progress=print)
    try:
        for set_id in args.only or SETS:
            by_folder = check(set_id, catalog)
            print(f"{set_id}: {sum(by_folder.values())} rows equal to the manifest ({', '.join(f'{k} {v}' for k, v in sorted(by_folder.items()))})")
    except Mismatch as e:
        print(f"\nDIFFERENCE: {e}\n\nFAILED")
        sys.exit(1)
    print("\nevery set equal to its manifest")


if __name__ == "__main__":
    main()
