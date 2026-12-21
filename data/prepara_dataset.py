"""
Prepares the dataset of a training, or of any set of data/manifests/, exactly as it was: it fetches the folders the sets read from
their source (data/sources.json: Hugging Face at a fixed commit, MIDV-Holo rebuilt from its FTP file), checks every image and label
against the manifests (data/manifest.py) and stops at the first difference, naming it. The folders it leaves are those train_recipe.sh
reads (DocCornerDataset and, next to it, DocCornerDataset_v2_1_extra); the report is <out>/prepara_dataset.json.

    python data/prepara_dataset.py <set or list> ... --out <work_dir>
    python data/prepara_dataset.py --run <run dir or its config.json> --out <work_dir>
    python data/prepara_dataset.py --all-published --out <work_dir>      # every set whose folders are all on Hugging Face
    python data/prepara_dataset.py <set or list> ... --dataset <dir> --extra <dir> --check-only     # a copy as it is, nothing fetched

  <set or list>   an id of data/manifests/index.json (v2_1/crit28_valdocs/train) or the list file it was written from
                  (splits/v2_1/crit28_valdocs/train.txt)
  --run           the sets of a run of the registry: its config.json names its lists by SHA-256 (run.data.lists), found in index.json
  --all-published every set of index.json whose folders all come from Hugging Face (setup_remote.sh without DATASET_SETS: the
                  whole published dataset, as before the manifests, but at the fixed commit and checked)
  --out           the work folder: <out>/DocCornerDataset and <out>/DocCornerDataset_v2_1_extra (setup_remote.sh: /workspace)
  --dataset, --extra   other places for the two folders
  --midvholo-source    images.tar of MIDV-Holo: its URL (default, read by byte range) or a local copy

A folder already in place is not fetched again, only checked (a second run, or a local copy). A folder of the source "local" is in
no public place: if it is missing the script stops and says which one (DATASET.md: what is not published yet).
Hugging Face is read without a token (the dataset is public). The check reads every needed folder once, 250 rows at a time
(data/manifest.py).
"""
import argparse
import json
import platform
import shutil
import sys
import time
from pathlib import Path

import pyarrow

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(1, str(HERE / "midvholo"))
import manifest as M  # noqa: E402
import rebuild as holo  # noqa: E402

DATASET_DIR, EXTRA_DIR = "DocCornerDataset", "DocCornerDataset_v2_1_extra"


class Stop(Exception):
    """Something the script cannot do: the message says what and what to do."""


def load_sources(path=M.SOURCES):
    return json.loads(Path(path).read_text())


def resolve_sets(items, index, repo=M.REPO):
    """Set ids from ids or list files (the file a manifest was written from, by path or by SHA-256 of its contents)."""
    by_path = {source: k for k, (source, _) in M.SETS.items() if source}
    by_sha = {e["names_sha256"]: k for k, e in index["manifests"].items() if e.get("names_sha256")}
    sets = []
    for item in items:
        if item in index["manifests"]:
            sets.append(item)
            continue
        path = Path(item)
        rel = str(path.resolve().relative_to(Path(repo).resolve())) if path.resolve().is_relative_to(Path(repo).resolve()) else item
        if rel in by_path and by_path[rel] in index["manifests"]:
            sets.append(by_path[rel])
        elif path.is_file() and M.file_sha256(path) in by_sha:
            sets.append(by_sha[M.file_sha256(path)])
        else:
            raise Stop(f"{item}: neither a set of data/manifests/index.json nor a list one was written from "
                       f"(sets: {', '.join(sorted(index['manifests']))})")
    return list(dict.fromkeys(sets))


def sets_of_run(run, index):
    """The sets of a run: its config.json names its lists by SHA-256 (run.data.lists), or the whole folders it read (--train_split)."""
    config = Path(run) / "config.json" if Path(run).is_dir() else Path(run)
    c = json.loads(config.read_text())
    lists = ((c.get("run") or {}).get("data") or {}).get("lists") or {}
    if lists:
        sets = []
        for role, entry in sorted(lists.items()):
            found = M.manifest_of(index, entry.get("sha256"), entry.get("path") or "")
            if found is None:
                raise Stop(f"{config}: its {role} list ({entry.get('path')}, sha256 {str(entry.get('sha256'))[:12]}) has no manifest")
            sets.append(found)
        return sets
    if c.get("train_split") == "train" and c.get("val_split") in ("val", "validation"):
        return ["folders/train", "folders/val"]
    raise Stop(f"{config}: names neither lists (run.data.lists) nor the folders train and val")


def published_sets(index, sources=None, manifests=M.MANIFESTS):
    """The sets of index.json whose folders all come from Hugging Face."""
    sources = sources or load_sources()
    return [s for s, e in index["manifests"].items()
            if all(sources["folders"].get(f, {}).get("from") == "huggingface" for f in e["folders"])]


def needed_folders(sets, manifests=M.MANIFESTS):
    """{folder: rows of the sets in it} over the manifests of the sets."""
    folders = {}
    for set_id in sets:
        for _, folder, _ in M.read_manifest(set_id, manifests):
            folders[folder] = folders.get(folder, 0) + 1
    return folders


def fetch_huggingface(folders, sources, dataset, extra, staging, progress=print):
    """Downloads the folders (their whole content: shards, names.txt, provenance.jsonl) and the small files of the root of the
    dataset at the fixed commit, then moves them into place."""
    from huggingface_hub import snapshot_download
    hf = sources["huggingface"]
    paths = [sources["folders"][f]["path"] for f in folders]
    patterns = [f"{p}/*" for p in paths] + list(hf["root_files"])
    progress(f"Hugging Face {hf['repo']} at {hf['revision'][:12]}: {', '.join(paths)}")
    snapshot_download(hf["repo"], repo_type=hf["repo_type"], revision=hf["revision"], allow_patterns=patterns, local_dir=staging)
    for name in hf["root_files"]:
        if (Path(staging) / name).is_file() and not (Path(dataset) / name).exists():
            Path(dataset).mkdir(parents=True, exist_ok=True)
            shutil.copyfile(Path(staging) / name, Path(dataset) / name)
    for folder, path in zip(folders, paths):
        target = M.folder_path(folder, dataset, extra)
        if not M.has_shards(Path(staging) / path):
            raise Stop(f"{hf['repo']} at {hf['revision'][:12]} has no shards in {path} (folder {folder})")
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            shutil.rmtree(target)
        shutil.move(str(Path(staging) / path), str(target))


def prepare(sets, dataset, extra, check_only=False, midvholo_source=holo.SOURCE_URL, staging=None, workers=4,
            sources=None, index=None, manifests=M.MANIFESTS, repo=M.REPO, progress=print):
    """Fetches what is missing (unless check_only) and checks every set. Returns the report (dict); raises M.Mismatch at the first
    difference, Stop when a folder cannot be had."""
    started = time.time()
    sources = sources or load_sources()
    index = index or json.loads((Path(manifests) / "index.json").read_text())
    dataset, extra = Path(dataset), Path(extra)
    folders = needed_folders(sets, manifests)
    unknown = sorted(set(folders) - set(sources["folders"]))
    if unknown:
        raise Stop(f"no source in data/sources.json for {', '.join(unknown)}")
    report = {"sets": {}, "folders": {}, "huggingface": {k: sources["huggingface"][k] for k in ("repo", "revision")},
              "dataset": str(dataset.resolve()), "extra": str(extra.resolve()),
              "software": {"python": platform.python_version(), "pillow": holo.Image.__version__,
                           "pyarrow": pyarrow.__version__, "machine": platform.platform()}}
    present = {f for f in folders if M.has_shards(M.folder_path(f, dataset, extra))}
    for f in sorted(folders):
        report["folders"][f] = {"rows_in_sets": folders[f], "from": sources["folders"][f]["from"],
                                "action": "already in place" if f in present else ("missing" if check_only else "fetched")}
    missing = sorted(set(folders) - present)
    if missing and check_only:
        raise Stop(f"--check-only: missing folders {', '.join(str(M.folder_path(f, dataset, extra)) for f in missing)}")
    local = [f for f in missing if sources["folders"][f]["from"] == "local"]
    if local:
        raise Stop("published nowhere and not in place: " + "; ".join(
            f"{f} -> {M.folder_path(f, dataset, extra)} ({sources['folders'][f].get('note', '')})" for f in local)
            + ". Copy them from the author's DocCornerDataset_v2_1_extra (DATASET.md)")
    equivalent = {}
    hf = [f for f in missing if sources["folders"][f]["from"] == "huggingface"]
    if hf:
        staging = Path(staging or dataset.parent / ".prepara_dataset_hf")
        fetch_huggingface(hf, sources, dataset, extra, staging, progress)
        shutil.rmtree(staging, ignore_errors=True)
    for f in missing:
        if sources["folders"][f]["from"] == "midvholo":
            target = M.folder_path(f, dataset, extra)
            rows = {name: fields for s in sets for name, folder, fields in M.read_manifest(s, manifests) if folder == f}
            batch = [r["filename"] for _, r in holo.provenance()]
            partial = len(rows) < len(batch)
            progress(f"MIDV-Holo: rebuilding {f} from {midvholo_source}" + (f" ({len(rows)} of its {len(batch)} images)" if partial else ""))
            holo.build(target, midvholo_source, names=sorted(rows) if partial else None, workers=workers, progress=progress)
            report["folders"][f]["images"] = len(rows) if partial else len(batch)
            compared = holo.compare(target, rows)
            equivalent[f] = compared["substitute"]
            report["folders"][f].update(rebuilt={"exact": compared["exact"], "equivalent": compared["equivalent"],
                                                 "largest_thumbnail_difference": compared["worst"][0],
                                                 "mean_thumbnail_difference": round(compared["worst"][1], 3)})
            progress(f"  {f}: {compared['exact']} images byte for byte, {compared['equivalent']} equivalent "
                     f"(other bytes, same image within the tolerance of rebuild.py)")
    progress("Check against the manifests")
    catalog = M.Catalog(dataset, extra, progress=progress, equivalent=equivalent)
    for set_id in sets:
        by_folder = M.check(set_id, catalog, repo=repo, manifests=manifests, index=index)
        entry = index["manifests"][set_id]
        report["sets"][set_id] = {"rows": sum(by_folder.values()), "folders": by_folder, "fingerprint": entry["manifest_sha256"],
                                  "names_from": entry["names_from"]}
        progress(f"{set_id}: {sum(by_folder.values())} rows equal to the manifest, fingerprint {entry['manifest_sha256'][:16]}")
    report["substituted"] = catalog.substituted
    report["seconds"] = round(time.time() - started, 1)
    return report


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("sets", nargs="*", help="ids of data/manifests/index.json or the list files they were written from")
    ap.add_argument("--run", type=Path, help="a run folder (or its config.json): its lists")
    ap.add_argument("--all-published", action="store_true", help="every set whose folders all come from Hugging Face")
    ap.add_argument("--out", type=Path, help="work folder: <out>/DocCornerDataset, <out>/DocCornerDataset_v2_1_extra")
    ap.add_argument("--dataset", type=Path)
    ap.add_argument("--extra", type=Path)
    ap.add_argument("--check-only", action="store_true", help="fetch nothing: check the folders in place")
    ap.add_argument("--midvholo-source", default=holo.SOURCE_URL, help="images.tar of MIDV-Holo: URL or local file")
    ap.add_argument("--workers", type=int, default=4, help="frames of MIDV-Holo read and rendered at a time")
    ap.add_argument("--report", type=Path, help="where to write the report (default <out>/prepara_dataset.json, or none)")
    args = ap.parse_args()
    index = json.loads(M.INDEX.read_text())
    try:
        sets = resolve_sets(args.sets, index) + (sets_of_run(args.run, index) if args.run else [])
        if args.all_published:
            sets += published_sets(index)
        if not sets:
            raise Stop("no set: give sets, lists or --run")
        if not args.out and not (args.dataset and args.extra):
            raise Stop("give --out, or --dataset and --extra")
        dataset = args.dataset or args.out / DATASET_DIR
        extra = args.extra or args.out / EXTRA_DIR
        report = prepare(list(dict.fromkeys(sets)), dataset, extra, args.check_only, args.midvholo_source, workers=args.workers,
                         index=index)
    except M.Mismatch as e:
        print(f"\nDIFFERENCE: {e}\n\nFAILED: the data are not those of the manifests")
        sys.exit(1)
    except Stop as e:
        print(f"\nSTOP: {e}\n\nFAILED")
        sys.exit(2)
    out = args.report or (args.out / "prepara_dataset.json" if args.out else None)
    if out:
        out.write_text(json.dumps(report, indent=1, ensure_ascii=False) + "\n")
    print(f"\nall {len(report['sets'])} sets equal to their manifests ({report['seconds']} s)"
          + (f"; report {out}" if out else ""))
    print(f"dataset {dataset}\nextra   {extra}   (train_recipe.sh: EXTRA_DATA, the default when it is next to the dataset)")


if __name__ == "__main__":
    main()
