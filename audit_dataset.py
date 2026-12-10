"""
Checks a dataset folder before it is published: what would become public besides pixels and labels.

Looks at every file of the folder and at every image inside the parquet shards:
  1. files: hidden files, files of an unexpected kind and, in text files, local paths, e-mail addresses
     and access tokens;
  2. shards: the same strings in the parquet metadata, in the file names and in the image 'path' field;
  3. images, in the shards and loose in the folder: metadata embedded in the file (EXIF with position,
     device, author; XMP; IPTC; other application segments) and the same strings inside them;
  4. with --published, file names that are neither in the copy already public nor start with one of
     --new_prefix: images whose origin is not accounted for.

Each of these blocks the publication: they are listed and the exit code is 1. JPEG comments without
those strings do not block: they are listed, to be read.

  usage: python audit_dataset.py <folder> [--published <folder already public>] [--new_prefix synth ...]
                                 [--exclude PATTERN ...] [--report audit.json] [--workers 6]
  --exclude takes the same patterns given to `hf upload --exclude`: those files are not looked at
  needs  pyarrow, pillow
"""
import argparse
import collections
import fnmatch
import io
import json
import os
import re
import struct
import sys
from multiprocessing import Pool

SUSPECT = re.compile(
    rb"(/Users/|/Volumes/|/home/|/private/|[A-Za-z]:\\Users\\"
    rb"|[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[a-z]{2,}"
    rb"|hf_[A-Za-z0-9]{20,})"
)
TEXT_KINDS = {".md", ".json", ".jsonl", ".txt", ".csv", ".tsv", ".yaml", ".yml"}
IMAGE_KINDS = {".jpg", ".jpeg", ".png"}
ALLOWED_HIDDEN = {".gitattributes"}
EXIF_IDENTITY = ("Make", "Model", "Artist", "Copyright", "HostComputer", "Software", "ImageDescription", "DateTime")
SEGMENT_NAMES = {0xE1: "XMP", 0xED: "IPTC"}
STRING = "local path, e-mail or token"


def suspect(data):
    """The first local path, e-mail address or token found in the bytes, as text; None if there is none."""
    hit = SUSPECT.search(data)
    return hit.group(0).decode("latin-1")[:80] if hit else None


def jpeg_segments(data):
    """(kind, body) of the metadata segments of a JPEG, up to the image data. Colour profiles are not metadata."""
    out, i = [], 2
    while i + 4 <= len(data) and data[i] == 0xFF:
        marker = data[i + 1]
        if marker in (0xDA, 0xD9):
            break
        size = struct.unpack(">H", data[i + 2:i + 4])[0]
        if size < 2:
            break
        body = data[i + 4:i + 2 + size]
        if marker == 0xE1 and body[:4] == b"Exif":
            out.append(("EXIF", body))
        elif marker == 0xFE:
            out.append(("comment", body))
        elif marker in SEGMENT_NAMES:
            out.append((SEGMENT_NAMES[marker], body))
        elif 0xE2 <= marker <= 0xEF and body[:11] != b"ICC_PROFILE" and body[:5] != b"Adobe":
            out.append((f"APP{marker - 0xE0} segment", body))
        i += 2 + size
    return out


def exif_summary(data):
    """What an EXIF block says about who took the picture and where."""
    from PIL import ExifTags, Image

    try:
        exif = Image.open(io.BytesIO(data)).getexif()
    except Exception:
        return "unreadable"
    tags = {ExifTags.TAGS.get(k, k): v for k, v in exif.items()}
    found = ["GPS position"] if exif.get_ifd(0x8825) else []
    found += [f"{t}={str(tags[t])[:40]!r}" for t in EXIF_IDENTITY if tags.get(t)]
    return ", ".join(found)


def image_findings(data):
    """What the bytes of one image carry besides the picture: (blocking [(kind, detail)], comments [text])."""
    blocking, comments = [], []
    if data[:2] != b"\xff\xd8":
        from PIL import Image

        try:
            image = Image.open(io.BytesIO(data))
            texts = {k: v for k, v in image.info.items() if isinstance(v, (str, bytes)) and k != "icc_profile"}
            has_exif = bool(image.getexif())
        except Exception:
            return [("image that cannot be read", data[:8].hex())], comments
        if has_exif or texts:
            blocking.append(("metadata in an image that is not a JPEG", ", ".join((["EXIF"] if has_exif else []) + sorted(texts))))
        for value in texts.values():
            hit = suspect(value.encode("latin-1", "replace") if isinstance(value, str) else value)
            if hit:
                blocking.append((f"{STRING} in image metadata", hit))
        return blocking, comments
    for kind, body in jpeg_segments(data):
        hit = suspect(body)
        if kind == "comment":
            comments.append(body.decode("latin-1").strip()[:80])
            if hit:
                blocking.append((f"{STRING} in a JPEG comment", hit))
            continue
        blocking.append((f"{kind} in an image", exif_summary(data) if kind == "EXIF" else ""))
        if hit:
            blocking.append((f"{STRING} in image metadata", hit))
    return blocking, comments


def audit_shard(job):
    """Everything one parquet shard carries: rows, file names, blocking findings, JPEG comments."""
    import pyarrow.parquet as pq

    path, rel = job
    out = {"rel": rel, "rows": 0, "names": [], "findings": [], "comments": []}
    shard = pq.ParquetFile(path)
    for key, value in (shard.schema_arrow.metadata or {}).items():
        hit = suspect(key) or suspect(value)
        if hit:
            out["findings"].append((f"{STRING} in the parquet metadata", rel, hit))
    missing = {"image", "filename"} - set(shard.schema_arrow.names)
    if missing:
        out["findings"].append(("shard without the expected columns", rel, ", ".join(sorted(missing))))
        return out
    for group in range(shard.num_row_groups):
        for row in shard.read_row_group(group, columns=["image", "filename"]).to_pylist():
            name, image = row["filename"], row["image"]
            where = f"{rel}  {name}"
            out["rows"] += 1
            out["names"].append(name)
            if suspect(name.encode()):
                out["findings"].append((f"{STRING} in a file name", where, suspect(name.encode())))
            if image.get("path") and image["path"] != name:
                out["findings"].append(("image 'path' field that is not the file name", where, image["path"][:120]))
            blocking, comments = image_findings(image["bytes"])
            out["findings"] += [(kind, where, detail) for kind, detail in blocking]
            out["comments"] += comments
    return out


def audit(folder, published=None, new_prefix=("synth",), exclude=(), workers=6, progress=False):
    """Audits the folder. Returns {"files", "splits", "findings" [(kind, where, detail)], "comments" {text: n}}."""
    findings, comments, files, shards = [], collections.Counter(), collections.Counter(), []
    for root, dirs, names in os.walk(folder):
        relroot = os.path.relpath(root, folder)
        rel_of = lambda n: n if relroot == "." else f"{relroot}/{n}"
        excluded = lambda r: any(fnmatch.fnmatch(r, p) or fnmatch.fnmatch(os.path.basename(r), p) for p in exclude)
        for d in sorted(dirs):
            if excluded(rel_of(d)):
                dirs.remove(d)
            elif d.startswith("."):
                findings.append(("hidden folder", rel_of(d), ""))
                dirs.remove(d)
        dirs.sort()
        for name in sorted(names):
            rel, path, kind = rel_of(name), os.path.join(root, name), os.path.splitext(name)[1].lower()
            if excluded(rel):
                continue
            if name.startswith(".") and name not in ALLOWED_HIDDEN:
                findings.append(("hidden file", rel, ""))
            elif kind == ".parquet":
                files["shards"] += 1
                shards.append((path, rel))
            elif kind in TEXT_KINDS or name in ALLOWED_HIDDEN:
                files["text files"] += 1
                with open(path, "rb") as f:
                    for number, line in enumerate(f, 1):
                        if suspect(line):
                            findings.append((f"{STRING} in a text file", f"{rel}:{number}", suspect(line)))
            elif kind in IMAGE_KINDS:
                files["loose images"] += 1
                with open(path, "rb") as f:
                    blocking, found = image_findings(f.read())
                findings += [(k, rel, detail) for k, detail in blocking]
                comments.update(found)
            else:
                findings.append(("file of an unexpected kind", rel, ""))

    known = None
    if published:
        import pyarrow.parquet as pq

        known = set()
        for root, _, names in os.walk(published):
            for name in names:
                if name.endswith(".parquet"):
                    known.update(pq.read_table(os.path.join(root, name), columns=["filename"]).column("filename").to_pylist())

    splits = collections.Counter()
    pool = Pool(workers) if workers > 1 and len(shards) > 1 else None
    results = pool.imap(audit_shard, shards) if pool else map(audit_shard, shards)
    for done, result in enumerate(results, 1):
        split = os.path.dirname(result["rel"]) or "."
        splits[split] += result["rows"]
        findings += result["findings"]
        comments.update(result["comments"])
        if known is not None:
            for name in result["names"]:
                if name not in known and not name.startswith(tuple(new_prefix)):
                    findings.append(("image neither published nor new by its name", f"{result['rel']}  {name}", ""))
        if progress:
            print(f"\r  shards read: {done}/{len(shards)}", end="", file=sys.stderr, flush=True)
    if pool:
        pool.close()
        pool.join()
    if progress and shards:
        print(file=sys.stderr)
    return {"files": dict(files), "splits": dict(splits), "findings": findings, "comments": dict(comments)}


def main():
    parser = argparse.ArgumentParser(description="Checks a dataset folder before it is published.")
    parser.add_argument("folder")
    parser.add_argument("--published", help="copy of the dataset that is already public: its images are accounted for")
    parser.add_argument("--new_prefix", nargs="+", default=["synth"], help="how the names of the images made for this version begin")
    parser.add_argument("--exclude", nargs="+", default=[], help="files left out of the upload, as in `hf upload --exclude`")
    parser.add_argument("--report", help="writes every finding to this JSON file")
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()

    result = audit(args.folder, args.published, args.new_prefix, args.exclude, args.workers, progress=True)
    files, splits, findings, comments = result["files"], result["splits"], result["findings"], result["comments"]
    print("files: " + ", ".join(f"{n} {k}" for k, n in files.items()))
    print(f"images in the shards: {sum(splits.values())}  (" + ", ".join(f"{s} {n}" for s, n in sorted(splits.items())) + ")")
    if not args.published:
        print("no --published copy given: the origin of the images was not checked")

    by_kind = collections.defaultdict(list)
    for kind, where, detail in findings:
        by_kind[kind].append((where, detail))
    for kind, items in by_kind.items():
        print(f"\nBLOCKS  {kind}: {len(items)}")
        for where, detail in items[:8]:
            print(f"    {where}  {detail}".rstrip())
        if len(items) > 8:
            print(f"    ... and {len(items) - 8} more" + (f" (all in {args.report})" if args.report else " (use --report to list them all)"))
    if comments:
        print(f"\nto read  JPEG comments: {sum(comments.values())}, {len(comments)} different")
        for text, n in sorted(comments.items(), key=lambda item: -item[1]):
            print(f"    {n:5d} x {text!r}")

    if args.report:
        with open(args.report, "w") as f:
            json.dump(result, f, indent=1)
    print()
    if findings:
        print(f"NOT TO BE PUBLISHED AS IT IS: {len(findings)} finding(s) of {len(by_kind)} kind(s)")
        sys.exit(1)
    print("nothing blocks the publication")


if __name__ == "__main__":
    main()
