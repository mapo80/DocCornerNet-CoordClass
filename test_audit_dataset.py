"""
Checks that audit_dataset.py finds each thing it promises to find, and nothing in a clean folder.

A small clean dataset folder is built, then one problem at a time is planted in a copy of it.

    python test_audit_dataset.py
"""
import io
import os
import shutil
import struct
import subprocess
import sys
import tempfile

import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image, PngImagePlugin

import audit_dataset as A

HERE = os.path.dirname(os.path.abspath(__file__))
failures = []


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}", flush=True)
    if not ok:
        failures.append(name)


def jpeg(seed=0, exif=None):
    buffer = io.BytesIO()
    image = Image.new("RGB", (32, 24), (seed * 40 % 255, 90, 160))
    image.save(buffer, "JPEG", quality=80, **({"exif": exif} if exif else {}))
    return buffer.getvalue()


def with_segment(data, marker, body):
    """The JPEG with one more segment right after the start marker."""
    return data[:2] + bytes([0xFF, marker]) + struct.pack(">H", len(body) + 2) + body + data[2:]


def gps_exif():
    exif = Image.Exif()
    exif[0x010F] = "ACME"
    exif[0x8825] = {1: "N", 2: (45.0, 30.0, 0.0), 3: "E", 4: (9.0, 10.0, 0.0)}
    return exif.tobytes()


def png(text=None):
    buffer = io.BytesIO()
    info = PngImagePlugin.PngInfo()
    if text:
        info.add_text("Author", text)
    Image.new("RGB", (16, 16), (10, 20, 30)).save(buffer, "PNG", pnginfo=info)
    return buffer.getvalue()


def write_shard(path, rows, metadata=None):
    """rows: [(filename, image bytes, image path)]"""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    table = pa.table({
        "image": [{"bytes": data, "path": image_path} for _, data, image_path in rows],
        "filename": [name for name, _, _ in rows],
        "is_negative": [False] * len(rows),
    })
    if metadata:
        table = table.replace_schema_metadata(metadata)
    pq.write_table(table, path)


def clean_folder(folder):
    write_shard(f"{folder}/train/data-00000.parquet", [(f"doc_{i}.jpg", jpeg(i), f"doc_{i}.jpg") for i in range(3)])
    write_shard(f"{folder}/train/data-00001.parquet", [("doc_3.jpg", with_segment(jpeg(3), 0xFE, b"AppleMark\n"), None)])
    write_shard(f"{folder}/val/data-00000.parquet", [("doc_4.jpg", jpeg(4), "doc_4.jpg"), ("doc_5.png", png(), "doc_5.png")])
    with open(f"{folder}/README.md", "w") as f:
        f.write("# Dataset\n\nSee https://huggingface.co/datasets/someone/something\n")
    with open(f"{folder}/dataset_info.json", "w") as f:
        f.write('{"splits": {"train": 4, "val": 2}}\n')
    with open(f"{folder}/.gitattributes", "w") as f:
        f.write("*.parquet filter=lfs diff=lfs merge=lfs -text\n")
    os.makedirs(f"{folder}/collages")
    with open(f"{folder}/collages/sample.jpg", "wb") as f:
        f.write(jpeg(9))


def kinds(result):
    return sorted({kind for kind, _, _ in result["findings"]})


def main(tmp):
    clean = f"{tmp}/clean"
    clean_folder(clean)
    result = A.audit(clean, workers=1)
    check("clean folder: nothing blocks", result["findings"] == [], str(result["findings"]))
    check("clean folder: rows counted by split", result["splits"] == {"train": 4, "val": 2}, str(result["splits"]))
    check("clean folder: files counted", result["files"] == {"shards": 3, "text files": 3, "loose images": 1}, str(result["files"]))
    check("clean folder: the plain JPEG comment is listed, not blocking", result["comments"] == {"AppleMark": 1}, str(result["comments"]))
    check("same result with several workers", A.audit(clean, workers=3) == result)

    def planted(name, plant, expected, where=None, **options):
        """Plants one problem in a copy of the clean folder: exactly the expected kind must be found."""
        folder = f"{tmp}/case"
        shutil.rmtree(folder, ignore_errors=True)
        shutil.copytree(clean, folder)
        plant(folder)
        found = A.audit(folder, workers=1, **options)
        ok = kinds(found) == sorted(expected)
        if ok and where:
            ok = any(where in w for _, w, _ in found["findings"])
        check(name, ok, str(found["findings"][:3]))
        return found

    def write(rel, data):
        def plant(folder):
            os.makedirs(os.path.dirname(f"{folder}/{rel}"), exist_ok=True)
            with open(f"{folder}/{rel}", "wb" if isinstance(data, bytes) else "w") as f:
                f.write(data)
        return plant

    def shard(rows, metadata=None):
        return lambda folder: write_shard(f"{folder}/train/data-00002.parquet", rows, metadata)

    text = f"{A.STRING} in a text file"
    planted("hidden file", write(".DS_Store", b"\0"), ["hidden file"], ".DS_Store")
    planted("hidden folder", write(".cache/huggingface/x.json", "{}"), ["hidden folder"], ".cache")
    planted("file of an unexpected kind", write("notes.docx", b"PK"), ["file of an unexpected kind"], "notes.docx")
    planted("local path in a text file", write("provenance.jsonl", '{"a": 1}\n{"src": "/Users/someone/data/x.jpg"}\n'), [text], "provenance.jsonl:2")
    planted("e-mail address in a text file", write("README.md", "contact: someone@example.org\n"), [text], "README.md:1")
    planted("token in a text file", write("dataset_info.json", '{"t": "hf_' + "a1B2" * 8 + '"}'), [text])
    planted("Windows path in a text file", write("notes.txt", "C:\\Users\\someone\\x"), [text])
    planted("local path in the parquet metadata", shard([("doc_6.jpg", jpeg(6), None)], {"source": "/Volumes/disk/build"}),
            [f"{A.STRING} in the parquet metadata"])
    planted("image path with a folder", shard([("doc_6.jpg", jpeg(6), "/tmp/build/doc_6.jpg")]),
            ["image 'path' field that is not the file name"], "doc_6.jpg")
    planted("local path in a file name", shard([("/home/someone/doc_6.jpg", jpeg(6), None)]), [f"{A.STRING} in a file name"])
    found = planted("EXIF in an image", shard([("doc_6.jpg", jpeg(6, gps_exif()), None)]), ["EXIF in an image"], "doc_6.jpg")
    detail = found["findings"][0][2] if found["findings"] else ""
    check("EXIF: position and device are named", "GPS position" in detail and "Make='ACME'" in detail, detail)
    planted("XMP in an image", shard([("doc_6.jpg", with_segment(jpeg(6), 0xE1, b"http://ns.adobe.com/xap/1.0/\0<x:xmpmeta/>"), None)]),
            ["XMP in an image"])
    planted("IPTC in an image", shard([("doc_6.jpg", with_segment(jpeg(6), 0xED, b"Photoshop 3.0\x008BIM"), None)]), ["IPTC in an image"])
    planted("other application segment in an image", shard([("doc_6.jpg", with_segment(jpeg(6), 0xE4, b"vendor data"), None)]),
            ["APP4 segment in an image"])
    planted("colour profile is not metadata", shard([("doc_6.jpg", with_segment(jpeg(6), 0xE2, b"ICC_PROFILE\0\1\1data"), None)]), [])
    planted("e-mail address in a JPEG comment", shard([("doc_6.jpg", with_segment(jpeg(6), 0xFE, b"by someone@example.org"), None)]),
            [f"{A.STRING} in a JPEG comment"])
    planted("local path inside image metadata", shard([("doc_6.jpg", with_segment(jpeg(6), 0xE1, b"http://ns.adobe.com/xap/1.0/\0/Users/someone/x.psd"), None)]),
            ["XMP in an image", f"{A.STRING} in image metadata"])
    planted("text inside a PNG", shard([("doc_6.png", png("someone"), None)]), ["metadata in an image that is not a JPEG"])
    planted("image that cannot be read", shard([("doc_6.jpg", b"not an image", None)]), ["image that cannot be read"])
    planted("EXIF in a loose image", write("collages/sample.jpg", jpeg(9, gps_exif())), ["EXIF in an image"], "collages/sample.jpg")
    planted("shard without the expected columns",
            lambda folder: pq.write_table(pa.table({"x": [1]}), f"{folder}/train/data-00002.parquet"), ["shard without the expected columns"])

    planted("--exclude leaves the file out", write("compact_report.json", '{"dir": "/Users/someone/build"}'), [], exclude=["compact_report.json"])
    planted("--exclude leaves a folder out", write("work/notes.docx", b"PK"), [], exclude=["work"])

    new = shard([("doc_0.jpg", jpeg(0), None), ("synthdoc_1.jpg", jpeg(1), None), ("stranger.jpg", jpeg(2), None)])
    found = planted("--published: an image neither published nor new", new, ["image neither published nor new by its name"],
                    "stranger.jpg", published=clean)
    check("--published: published and new images pass", len(found["findings"]) == 1, str(found["findings"]))
    planted("--new_prefix names what is new", new, [], published=clean, new_prefix=["synth", "stranger"])
    planted("without --published the origin is not checked", new, [])

    script = [sys.executable, os.path.join(HERE, "audit_dataset.py")]
    run = subprocess.run(script + [clean], capture_output=True, text=True)
    ok = run.returncode == 0 and "nothing blocks the publication" in run.stdout
    check("command: exit code 0 on the clean folder", ok, "" if ok else run.stdout[-300:] + run.stderr[-200:])
    write(".DS_Store", b"\0")(clean)
    report = f"{tmp}/report.json"
    run = subprocess.run(script + [clean, "--report", report], capture_output=True, text=True)
    ok = run.returncode == 1 and "BLOCKS  hidden file: 1" in run.stdout
    check("command: exit code 1 when something blocks", ok, "" if ok else run.stdout[-300:] + run.stderr[-200:])
    check("command: the report file is written", os.path.exists(report) and '"hidden file"' in open(report).read())

if __name__ == "__main__":  # the audit starts worker processes, which import this file again
    with tempfile.TemporaryDirectory() as tmp:
        main(tmp)
    print()
    if failures:
        print(f"{len(failures)} FAILED: " + "; ".join(failures))
        sys.exit(1)
    print("all checks passed")
