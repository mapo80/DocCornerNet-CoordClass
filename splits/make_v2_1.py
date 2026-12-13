"""
Split v2.1 of DocCornerDataset_v2_compact: lists of file names over the parquet folders as they are. The
dataset is not rewritten; train_fast.py --train_list/--val_list read the listed rows from the union of the
folders train, val and val_synth, and with --extra_data <extra_dir> of the folders of the synthetic images
made for this split (train_synth, val_synth, control_synth). The test folder is not touched.

    python splits/make_v2_1.py <dataset_dir> <extra_dir>    # writes splits/v2_1/ (control.txt, excluded.tsv are read)
    python splits/check_v2_1.py <dataset_dir> <extra_dir>   # the checks; fails if one is violated

Inputs: relations/groups.tsv and relations/halo.tsv.gz (relations.py), v2_1/control.txt (the control set
approved on 2026-12-11, made by work/gradino0/controllo/make_control_set.py, seed 20261211: never used for a
training choice), v2_1/excluded.tsv (real images left out of every list, each with its reason), from the dataset
folder the rows (names, labels, SHA-1 of the image bytes) and provenance.jsonl (sources of each synthetic image,
suspect labels), and from <extra_dir> the same for the synthetic images of the corrected generator made from the
real train (train_synth), from val.txt (val_synth) and from control.txt (control_synth). Every field of their
provenance.jsonl whose name ends in "_photo" names a source photo of the dataset (scene_photo, document_photo).

What it does, by whole groups of related images (relations/groups.tsv):
  control     the approved list. The other members of its groups and the halo of its groups (images that only
              look alike, one hop) are left out of every list; so are the synthetics made from them.
  val         groups with no member in the current train ("free": taking them costs training nothing), plus
              groups of the current train of at most --max_group images and no suspect label ("paid"), chosen
              with --seed in passes. Per source, the documents (and the empty scenes) of val are at most the
              share that source has of the available ones, i.e. of the new train ("quota").
                1. small documents: per area band (< 5%, 5-10%) up to --scarce_share of those available, groups
                   of at most --max_group_small images, beyond the quotas;
                2. documents with a corner within 1% of the border: up to --scarce_share of those available;
                3. the sources of the dataset's val_synth images (scene and document photo), whole, when no
                   synthetic image of the current train was made from them. Those images are no longer listed
                   (below), but this pass chose part of the real val, from which the synthetics of <extra_dir>
                   were then made: it stays, or val and its synthetics would no longer match;
                4. the rest, up to --val_docs documents;
                5. --val_negatives empty scenes.
              In every pass: free groups first, then paid groups (a group that touches the test is neither);
              in both, groups with no look-alike (halo) among the available images before the others, then at
              random with weight 1 / (1 + look-alikes + synthetics of the current train made from the group).
  train       everything else of train and val: the rest of train, and the val images whose group is not taken
              for val (most of them touch the current train: already seen by every model trained on it).
              Not: control, val, the halo of the control (and of val with --val_halo: not done, it would cost
              a sixth of train), free groups that touch the test (moving them into train would make test images
              seen), and the images of excluded.tsv (taken out after the choice of val, which they do not change).
  synthetic   the synthetics of the old generator (the dataset's train and val_synth) are in no list: it got the
              corner order wrong in about a fifth of them. They still weigh in the choice of val as before (cost
              of a group = synthetics of the current train made from it), so the real lists do not change.
              Train has every image of <extra_dir>/train_synth, val every image of <extra_dir>/val_synth,
              control_synth.txt every image of <extra_dir>/control_synth; each of their sources must be a real
              image of train.txt, val.txt, respectively control.txt, or nothing is written.
  copies      images with the same bytes: one copy is kept (the first name in sort order), in train and val. If
              the labels of the copies differ by more than --label_tolerance (any coordinate, fraction of the
              side) every copy is left out, and listed in label_conflicts.tsv.
  test        not modified: test_clean.txt are the test images whose group has no member in the new train,
              test_seen.txt the others.
"""
import argparse
import collections
import gzip
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
FOLDERS = ("train", "val", "val_synth", "test")          # test_reviewed is a subset of test
# folder of <extra_dir> -> (the list its images go in, the list its sources must be in)
EXTRA = {"train_synth": ("train", "train"), "val_synth": ("val", "val"), "control_synth": ("control_synth", "control")}
CORNERS = [f"corner_{c}_{a}" for c in ("tl", "tr", "br", "bl") for a in ("x", "y")]
BINS = [(0, .05, "<5%"), (.05, .10, "5-10%"), (.10, .20, "10-20%"), (.20, .40, "20-40%"), (.40, .60, "40-60%"), (.60, 9, ">60%")]
SMALL = 0.10
BORDER = 0.01


def area_bin(a):
    return next(name for lo, hi, name in BINS if lo <= a < hi)


def source(name):
    return re.match(r"^(.*?)_\d+\.\w+$", name).group(1)


def quad_area(c):
    x, y = c[0::2], c[1::2]
    return 0.5 * abs(float((x * np.roll(y, -1) - np.roll(x, -1) * y).sum()))


class Row:
    __slots__ = ("split", "name", "neg", "coords", "sha1", "area", "near", "small")

    def __init__(self, split, name, neg, coords, sha1):
        self.split, self.name, self.neg, self.coords, self.sha1 = split, name, neg, coords, sha1
        self.area = 0.0 if neg else quad_area(coords)
        self.near = (not neg) and bool(((coords < BORDER) | (coords > 1 - BORDER)).any())
        self.small = (not neg) and self.area < SMALL


def read_rows(dataset: Path, folders=FOLDERS, may_be_empty=False):
    """Every row of the folders, without decoding: label, SHA-1 of the bytes. One shard, 250 rows at a time."""
    rows = {}
    for folder in folders:
        shards = sorted((dataset / folder).glob("*.parquet"))
        if not shards and not may_be_empty:
            raise SystemExit(f"no parquet shard in {dataset / folder}")
        for shard in shards:
            for batch in pq.ParquetFile(shard).iter_batches(batch_size=250, columns=["filename", "is_negative", "image"] + CORNERS):
                names = batch.column("filename").to_pylist()
                neg = batch.column("is_negative").to_pylist()
                data = batch.column("image").field("bytes").to_pylist()
                xy = np.stack([batch.column(c).to_numpy(zero_copy_only=False) for c in CORNERS], axis=1).astype(np.float64)
                for k, n in enumerate(names):
                    if n in rows:
                        raise SystemExit(f"{n} is in {rows[n].split} and in {folder}: the lists need unique names")
                    rows[n] = Row(folder, n, bool(neg[k]), xy[k], hashlib.sha1(data[k]).hexdigest())
    return rows


def fingerprint(rows):
    """SHA-256 of every row (folder, name, SHA-1 of the bytes, negative flag, label to 6 decimals), in name order."""
    h = hashlib.sha256()
    for n in sorted(rows):
        r = rows[n]
        h.update(f"{r.split}\t{n}\t{r.sha1}\t{int(r.neg)}\t{' '.join(f'{v:.6f}' for v in r.coords)}\n".encode())
    return h.hexdigest()


def read_groups(path):
    group = {}
    with open(path) as f:
        next(f)
        for line in f:
            _, name, g, _ = line.rstrip("\n").split("\t")
            group[name] = int(g)
    return group


def read_halo(path):
    halo = collections.defaultdict(set)
    with gzip.open(path, "rt") as f:
        next(f)
        for line in f:
            a, b = line.rstrip("\n").split("\t")
            halo[a].add(b)
            halo[b].add(a)
    return halo


def weighted_order(rng, items, weight):
    """Items in a random order where heavier items tend to come first (Efraimidis-Spirakis keys)."""
    if not items:
        return []
    u = rng.random(len(items))
    keys = np.log(u) / np.array([weight(i) for i in items])
    return [items[i] for i in np.argsort(-keys, kind="stable")]


def read_provenance(path):
    with open(path) as f:
        return {r["filename"]: r for r in map(json.loads, f)}


def photo_sources(record):
    """The photos of the dataset a synthetic image of <extra_dir> was made from: every field named *_photo."""
    found = [v for k, v in sorted(record.items()) if k.endswith("_photo") and v]
    if not found:
        raise SystemExit(f"{record['filename']}: no *_photo field names a source photo in provenance.jsonl ({sorted(record)})")
    return found


def read_excluded(path):
    """excluded.tsv: name and reason of the real images left out of every list."""
    with open(path) as f:
        if next(f).rstrip("\n").split("\t") != ["filename", "reason"]:
            raise SystemExit(f"{path}: the header must be filename<TAB>reason")
        out = {}
        for line in f:
            name, reason = line.rstrip("\n").split("\t")
            if not reason.strip():
                raise SystemExit(f"{path}: {name} has no reason")
            out[name] = reason
    return out


def build(args):
    rows = read_rows(args.dataset)
    prov = read_provenance(args.dataset / "provenance.jsonl")
    for folder in EXTRA:
        if not (args.extra / folder / "provenance.jsonl").is_file():
            raise SystemExit(f"{args.extra} has no {folder} (with its provenance.jsonl): the split needs "
                             f"{', '.join(EXTRA)} of the corrected generator")
    xrows = read_rows(args.extra, EXTRA, may_be_empty=True)
    xprov = {k: read_provenance(args.extra / k / "provenance.jsonl") for k in EXTRA}
    clash = sorted(set(rows) & set(xrows))
    if clash:
        raise SystemExit(f"{len(clash)} names of {args.extra} are rows of the dataset too, e.g. {clash[:3]}")
    group = read_groups(args.relations / "groups.tsv")
    halo = read_halo(args.relations / "halo.tsv.gz")
    control = args.control.read_text().split()
    excluded = read_excluded(args.excluded)

    is_synth = {n for n, r in prov.items() if "scene_photo" in r}
    real = {n for n, r in rows.items() if n not in is_synth}
    if real != set(group):
        raise SystemExit(f"groups.tsv and the dataset differ: {len(real - set(group))} real images without a group, "
                         f"{len(set(group) - real)} grouped images not in the dataset")
    synth = {n: (prov[n]["scene_photo"], prov[n].get("document_photo")) for n in rows if n in is_synth}
    sources_of = {n: [s for s in pair if s] for n, pair in synth.items()}
    suspect = {n for n, r in prov.items() if r["label"] == "suspect_source"}
    made_from = collections.Counter(s for n, ss in sources_of.items() if rows[n].split == "train" for s in ss)
    members = collections.defaultdict(list)
    for n, g in group.items():
        members[g].append(n)
    for g in members:
        members[g].sort()
    tv = lambda g: [n for n in members[g] if rows[n].split in ("train", "val")]
    in_train_now = {g for g, ks in members.items() if any(rows[n].split == "train" for n in ks)}
    touches_test = {g for g, ks in members.items() if any(rows[n].split == "test" for n in ks)}

    # ------------------------------------------------------------------ control and what it keeps out
    missing = [n for n in control if n not in real or rows[n].split != "train"]
    if missing:
        raise SystemExit(f"{len(missing)} control names are not real train images, e.g. {missing[:3]}")
    missing = [n for n in excluded if n not in real or rows[n].split not in ("train", "val") or n in control]
    if missing:
        raise SystemExit(f"{len(missing)} names of {args.excluded.name} are not real train/val images outside the control, e.g. {missing[:3]}")
    control_groups = {group[n] for n in control}
    control_set = set(control)
    control_rest = {n for g in control_groups for n in tv(g)} - control_set
    control_halo = {h for g in control_groups for n in members[g] for h in halo[n]
                    if rows[h].split in ("train", "val") and group[h] not in control_groups}
    out = {"control group, not in the control list": control_rest, "halo of the control": control_halo}
    available = {n for n in real if rows[n].split in ("train", "val")} - control_set - control_rest - control_halo

    # ------------------------------------------------------------------ copies
    copies = collections.defaultdict(list)
    for n in sorted(available):
        copies[rows[n].sha1].append(n)
    conflicts = []
    conflict_names, duplicate_of = set(), {}
    for sha, ks in copies.items():
        if len(ks) < 2:
            continue
        negs = {rows[n].neg for n in ks}
        spread = 1.0 if len(negs) > 1 else float(np.abs(np.stack([rows[n].coords for n in ks]) - rows[ks[0]].coords).max())
        if spread > args.label_tolerance:
            conflicts.append((sha, ks, spread))
            conflict_names.update(ks)
        else:
            for n in ks[1:]:
                duplicate_of[n] = ks[0]
    out["copies with different labels"] = conflict_names
    kept = lambda n: n not in conflict_names and n not in duplicate_of          # the one copy that is listed

    # ------------------------------------------------------------------ validation
    cand_groups = sorted({group[n] for n in available})
    eff = {g: [n for n in tv(g) if n in available and kept(n)] for g in cand_groups}
    docs_pool = [n for g in cand_groups for n in eff[g] if not rows[n].neg]
    negs_pool = [n for g in cand_groups for n in eff[g] if rows[n].neg]
    share = collections.Counter(source(n) for n in docs_pool)
    quota = {s: int(round(args.val_docs * c / len(docs_pool))) for s, c in share.items()}
    nshare = collections.Counter(source(n) for n in negs_pool)
    nquota = {s: int(round(args.val_negatives * c / len(negs_pool))) for s, c in nshare.items()}
    small_bin = lambda n: area_bin(rows[n].area) if rows[n].small else None
    cap = {b: int(args.scarce_share * sum(small_bin(n) == b for n in docs_pool)) for b in ("<5%", "5-10%")}
    cap["near"] = int(args.scarce_share * sum(rows[n].near for n in docs_pool))

    def look_alikes(g):
        """Available images of other groups that only look like a member of g (its halo)."""
        return {h for n in members[g] for h in halo[n] if h in available and group[h] != g}

    size = {g: len([n for n in tv(g) if n in available]) for g in cand_groups}
    # a group with a member in the test never goes to val: the epoch would be chosen on relatives of the test
    free = [g for g in cand_groups if g not in in_train_now and g not in touches_test and eff[g]]
    paid = [g for g in cand_groups if g in in_train_now and g not in touches_test and eff[g]
            and not any(n in suspect for n in members[g]) and size[g] <= max(args.max_group, args.max_group_small)]
    hcost = {g: len(look_alikes(g)) for g in free + paid}
    rng = np.random.default_rng(args.seed)
    free = weighted_order(rng, free, lambda g: 1.0 / (1.0 + hcost[g]))
    free.sort(key=lambda g: hcost[g] > 0)                  # groups with no look-alike outside them first
    paid = weighted_order(rng, paid, lambda g: 1.0 / (1.0 + hcost[g] + sum(made_from[n] for n in tv(g))))
    paid.sort(key=lambda g: hcost[g] > 0)
    candidate = set(free) | set(paid)

    chosen, taken, count, done = [], collections.Counter(), collections.Counter(), set()

    def size_ok(g, limit):
        return g not in in_train_now or size[g] <= limit

    def per_source(gs, negative):
        return collections.Counter(source(n) for g in gs for n in eff[g] if rows[n].neg == negative)

    def fits(gs):
        return (all(taken[s] + c <= quota.get(s, 0) for s, c in per_source(gs, False).items())
                and all(taken[s] + c <= nquota.get(s, 0) for s, c in per_source(gs, True).items()))

    def scarce(gs):
        return collections.Counter(k for g in gs for n in eff[g] for k in (small_bin(n), "near" if rows[n].near else None) if k)

    def take(g):
        chosen.append(g)
        done.add(g)
        for n in eff[g]:
            taken[source(n)] += 1
            count["neg" if rows[n].neg else "doc"] += 1
        count.update(scarce([g]))

    has_docs = lambda g: not all(rows[n].neg for n in eff[g])
    order = free + paid
    for g in order:                                        # 1. small documents, beyond the source quotas
        k = scarce([g])
        if (k["<5%"] or k["5-10%"]) and g not in done and size_ok(g, args.max_group_small) \
                and all(count[b] + k[b] <= cap[b] for b in ("<5%", "5-10%")):
            take(g)
    for g in order:                                        # 2. corners at the border
        k = scarce([g])
        if k["near"] and g not in done and size_ok(g, args.max_group) and count["near"] + k["near"] <= cap["near"] and fits([g]):
            take(g)
    group_cost = lambda g: hcost.get(g, 0) + (sum(made_from[n] for n in tv(g)) if g in in_train_now else 0)
    bundles = weighted_order(rng, sorted(n for n in synth if rows[n].split == "val_synth"),
                             lambda n: 1.0 / (1.0 + sum(group_cost(group[x]) for x in sources_of[n])))
    for n in bundles:                                      # 3. whole sources of val_synth images
        need = sorted({group[x] for x in sources_of[n]} - done)
        if all(x in available for x in sources_of[n]) and all(g in candidate and size_ok(g, args.max_group) for g in need) \
                and not any(made_from[m] for g in need if g in in_train_now for m in tv(g)) \
                and fits(need) and count["doc"] + sum(per_source(need, False).values()) <= args.val_docs \
                and count["near"] + scarce(need)["near"] <= cap["near"]:
            for g in need:
                take(g)
    for g in order:                                        # 4. the rest of the documents
        if count["doc"] >= args.val_docs:
            break
        if g not in done and size_ok(g, args.max_group) and has_docs(g) and fits([g]):
            take(g)
    for g in order:                                        # 5. empty scenes
        if count["neg"] >= args.val_negatives:
            break
        if g not in done and size_ok(g, args.max_group) and not has_docs(g) and fits([g]):
            take(g)
    val_groups = set(chosen)

    # ------------------------------------------------------------------ assignment of the groups
    val_halo = set()
    if args.val_halo:
        val_halo = {h for g in val_groups for n in members[g] for h in halo[n]
                    if h in available and group[h] not in val_groups}
    out["halo of val"] = val_halo
    left_test = {g for g in cand_groups if g not in in_train_now and g in touches_test}
    out["group touching the test and not the current train"] = {n for g in left_test for n in tv(g) if n in available}
    test_bytes = {r.sha1 for r in rows.values() if r.split == "test"}
    out["same bytes as a test image"] = {n for n in available if rows[n].sha1 in test_bytes}
    assign = {}
    for g in members:
        assign[g] = ("control" if g in control_groups else "val" if g in val_groups
                     else None if g in left_test or g not in cand_groups else "train")
    # a train/val image is listed if its group is assigned there, it is the kept copy and nothing keeps it out
    lists = {"train": [], "val": [], "control": sorted(control), "control_synth": []}
    out["excluded.tsv"] = set()
    for n in sorted(available):
        a = assign[group[n]]
        if a in ("train", "val") and kept(n) and n not in val_halo and n not in out["same bytes as a test image"]:
            if n in excluded:
                out["excluded.tsv"].add(n)
            else:
                lists[a].append(n)

    # the synthetics of the old generator: in no list
    synth_out = collections.Counter(rows[n].split for n in synth)
    # the synthetics of <extra_dir>, every one, in the list their sources were taken from (real images only)
    listed = {k: set(v) for k, v in lists.items()}
    for folder, (target, home) in EXTRA.items():
        names = sorted(n for n, r in xrows.items() if r.split == folder)
        if set(names) != set(xprov[folder]):
            raise SystemExit(f"{folder}: the rows and provenance.jsonl of {args.extra} name different images")
        outside = [f"{n} <- {s}" for n in names for s in photo_sources(xprov[folder][n]) if s not in listed[home]]
        if outside:
            raise SystemExit(f"{folder}: {len(outside)} sources are not real images of {home}.txt, e.g. {outside[:3]}")
        lists[target].extend(names)
    for k in lists:
        lists[k].sort()

    in_train = set(lists["train"])
    train_groups = {group[n] for n in in_train if n in group}
    test = sorted(n for n, r in rows.items() if r.split == "test")
    lists["test_clean"] = [n for n in test if group[n] not in train_groups]
    lists["test_seen"] = [n for n in test if group[n] in train_groups]
    return dict(rows=rows, xrows=xrows, synthetic=set(synth) | set(xrows), halo=halo, lists=lists, out=out, excluded=excluded,
                conflicts=conflicts, duplicate_of=duplicate_of, synth_out=synth_out, cap=cap, chosen=chosen,
                in_train_now=in_train_now)


# ---------------------------------------------------------------------- tables
def describe(rows, names, synthetic):
    real = [n for n in names if n not in synthetic]
    syn = [n for n in names if n in synthetic]
    docs = [n for n in real if not rows[n].neg]
    sdocs = [n for n in syn if not rows[n].neg]
    bins = collections.Counter(area_bin(rows[n].area) for n in docs)
    sbins = collections.Counter(area_bin(rows[n].area) for n in sdocs)
    return {"rows": len(names), "real": len(real), "real_documents": len(docs), "real_empty": len(real) - len(docs),
            "synthetic": len(syn), "synthetic_documents": len(sdocs), "synthetic_empty": len(syn) - len(sdocs),
            "real_area": {b: bins[b] for _, _, b in BINS}, "synthetic_area": {b: sbins[b] for _, _, b in BINS},
            "real_near_border": sum(rows[n].near for n in docs)}


def pct(a, b):
    return f"{100 * a / b:.1f}%" if b else "-"


def tables(res, summary):
    dataset, lists, synthetic = res["rows"], res["lists"], res["synthetic"]
    rows = {**dataset, **res["xrows"]}                     # both have a folder val_synth: the old sets are the dataset's
    old = {"train (old)": sorted(n for n, r in dataset.items() if r.split == "train"),
           "val (old)": sorted(n for n, r in dataset.items() if r.split == "val"),
           "val_synth (old)": sorted(n for n, r in dataset.items() if r.split == "val_synth")}
    sets = {**old, "train": lists["train"], "val": lists["val"], "control": lists["control"],
            "control_synth": lists["control_synth"], "test": sorted(n for n, r in dataset.items() if r.split == "test"),
            "test_clean": lists["test_clean"], "test_seen": lists["test_seen"]}
    d = {k: describe(rows, v, synthetic) for k, v in sets.items()}
    md = ["| list | rows | real documents | real empty scenes | synthetic documents | synthetic empty | 224 px cache |",
          "|---|---:|---:|---:|---:|---:|---:|"]
    for k, v in d.items():
        md.append(f"| {k} | {v['rows']} | {v['real_documents']} | {v['real_empty']} | {v['synthetic_documents']} | "
                  f"{v['synthetic_empty']} | {v['rows'] * 224 * 224 * 3 / 1e9:.2f} GB |")
    md += ["", "Real documents by area of the document (fraction of the frame), and with a corner within 1% of the border:", "",
           "| list | " + " | ".join(b for _, _, b in BINS) + " | corner at the border |", "|---|" + "---:|" * (len(BINS) + 1)]
    for k, v in d.items():
        n = v["real_documents"]
        md.append(f"| {k} | " + " | ".join(f"{pct(v['real_area'][b], n)} ({v['real_area'][b]})" for _, _, b in BINS)
                  + f" | {pct(v['real_near_border'], n)} ({v['real_near_border']}) |")
    md += ["", "Synthetic documents by area:", "", "| list | " + " | ".join(b for _, _, b in BINS) + " |", "|---|" + "---:|" * len(BINS)]
    for k, v in d.items():
        if v["synthetic_documents"]:
            md.append(f"| {k} | " + " | ".join(str(v["synthetic_area"][b]) for _, _, b in BINS) + " |")

    srcs = sorted({source(n) for n in rows if n not in synthetic})
    cols = ["train (old)", "train", "val (old)", "val", "control", "test_clean", "test_seen"]
    cnt = {k: collections.Counter(source(n) for n in sets[k] if n not in synthetic) for k in cols}
    tot = {k: sum(cnt[k].values()) for k in cols}
    md += ["", "Real images per source (documents and empty scenes), and share of the list:", "",
           "| source | " + " | ".join(cols) + " |", "|---|" + "---:|" * len(cols)]
    for s in srcs:
        md.append(f"| {s} | " + " | ".join(f"{cnt[k][s]} ({pct(cnt[k][s], tot[k])})" for k in cols) + " |")
    md.append("| **total** | " + " | ".join(f"**{tot[k]}**" for k in cols) + " |")
    summary["lists_described"] = d
    return "\n".join(md) + "\n"


def parser():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("dataset", type=Path)
    ap.add_argument("extra", type=Path, help="the folder of the synthetic images made for this split (train_synth, val_synth, control_synth)")
    ap.add_argument("--out", type=Path, default=HERE / "v2_1")
    ap.add_argument("--relations", type=Path, default=HERE / "relations")
    ap.add_argument("--control", type=Path, default=HERE / "v2_1" / "control.txt", help="the approved control set (read only)")
    ap.add_argument("--excluded", type=Path, default=HERE / "v2_1" / "excluded.tsv",
                    help="real images left out of every list, with the reason (read only)")
    ap.add_argument("--seed", type=int, default=20261211)
    ap.add_argument("--val_docs", type=int, default=2500, help="real documents in val")
    ap.add_argument("--val_negatives", type=int, default=350, help="real empty scenes in val")
    ap.add_argument("--max_group", type=int, default=10, help="largest group of the current train moved to val")
    ap.add_argument("--max_group_small", type=int, default=30, help="the same, for groups with small documents")
    ap.add_argument("--scarce_share", type=float, default=0.5,
                    help="at most this share of the available small documents, and of those at the border, goes to val")
    ap.add_argument("--label_tolerance", type=float, default=1 / 224,
                    help="copies whose labels differ by more (fraction of the side; 1/224 = one pixel at 224) are left out")
    ap.add_argument("--val_halo", action="store_true",
                    help="keep the halo of val out of train too, as that of the control (not done: see the README)")
    return ap


def main():
    args = parser().parse_args()

    res = build(args)
    rows, lists = res["rows"], res["lists"]
    args.out.mkdir(parents=True, exist_ok=True)
    for k in ("train", "val", "control_synth", "test_clean", "test_seen"):
        (args.out / f"{k}.txt").write_text("\n".join(lists[k]) + "\n")
    with open(args.out / "label_conflicts.tsv", "w") as f:
        f.write("sha1\tmax_difference\tcopies\n")
        for sha, ks, spread in sorted(res["conflicts"], key=lambda c: (-c[2], c[0])):
            f.write(f"{sha}\t{spread:.4f}\t{','.join(f'{rows[n].split}/{n}' for n in ks)}\n")

    old_val_real = [n for n, r in rows.items() if r.split == "val"]
    train_set, val_set = set(lists["train"]), set(lists["val"])
    dup_place = collections.Counter("train" if k in train_set else "val" if k in val_set else "elsewhere"
                                    for k in res["duplicate_of"].values())
    summary = {
        "dataset_fingerprint_sha256": fingerprint(rows),
        "dataset_rows": dict(collections.Counter(r.split for r in rows.values())),
        "extra_fingerprint_sha256": fingerprint(res["xrows"]),
        "extra_rows": dict(collections.Counter(r.split for r in res["xrows"].values())),
        "options": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items() if k not in ("dataset", "extra", "out", "relations", "control", "excluded")},
        "lists": {k: {"names": len(v), "md5": hashlib.md5(("\n".join(v) + "\n").encode()).hexdigest()} for k, v in lists.items()},
        "left_out": {k: len(v) for k, v in res["out"].items()},
        "old_generator_synthetics_left_out": dict(res["synth_out"]),
        "excluded": {n: res["excluded"][n] for n in sorted(res["excluded"])},
        "extra_synthetics_listed": {f: sum(r.split == f for r in res["xrows"].values()) for f in EXTRA},
        "label_conflicts": {"sha1": len(res["conflicts"]), "images": sum(len(c[1]) for c in res["conflicts"]),
                            "of_which_train_old": sum(rows[n].split == "train" for c in res["conflicts"] for n in c[1]),
                            "of_which_val_old": sum(rows[n].split == "val" for c in res["conflicts"] for n in c[1])},
        "copies_dropped": dict(dup_place),
        "old_val_real_into_train": sum(n in train_set for n in old_val_real),
        # the residual the groups do not catch: listed images that only look like an image of the new train
        "with_halo_in_train": {k: sum(1 for n in lists[k] if any(h in train_set for h in res["halo"].get(n, ())))
                               for k in ("val", "control", "test_clean", "test_seen")},
        "val_groups": len(res["chosen"]),
        "val_groups_from_current_train": sum(g in res["in_train_now"] for g in res["chosen"]),
        "caps": res["cap"],
    }
    (args.out / "composition.md").write_text(tables(res, summary))
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps({k: v for k, v in summary.items() if k != "lists_described"}, indent=1))
    if not lists["control_synth"]:
        print("WARNING: control_synth.txt is empty: the control set has no synthetic part")
    elif len(lists["control_synth"]) < 100:
        print(f"WARNING: control_synth.txt has only {len(lists['control_synth'])} images")


if __name__ == "__main__":
    main()
