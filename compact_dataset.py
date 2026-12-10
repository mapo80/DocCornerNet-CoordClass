"""
Rewrites a DocCornerDataset folder with every image at the smallest JPEG that still looks the same.

The images of DocCornerDataset were saved twice: once by their source (typically around quality 75),
then again at quality 95. The second save doubled the bytes without adding detail. Re-encoding at the
quality of the first save gives the pixels back almost exactly, at about half the size.

For each image, with the pixel size unchanged:
  1. qualities are tried from the lowest up; the first one whose result stays within the fidelity floor
     against the stored image is taken (--psnr on the RGB channels and --ssim on the luminance);
  2. if no quality passes, or the result is not smaller, the image is repacked without touching a
     single pixel (jpegtran: optimized Huffman tables, progressive);
  3. images that are not plain JPEGs (other format, EXIF rotation, colour profile) are copied as they are.

With --lossless_splits, the images of the named splits only go through step 2: their pixels stay
identical, so every number measured on those splits stays exactly the same (use it for validation and test).

With --max_side N, images larger than N are first reduced to N on the long side (area filter) and saved
at --resized_quality. This does remove detail: it is off unless asked for.

Rows, order, file names, labels and schema are unchanged. Other files of the folder are copied.

  usage: python compact_dataset.py <source_dir> <output_dir> [--psnr 48] [--ssim 0.995]
                                   [--lossless_splits val,test] [--max_side N] [--resized_quality 92] [--workers 6]
  writes <output_dir>/<split>/*.parquet and <output_dir>/compact_report.json
  needs  pyarrow, pillow, opencv, numpy, and the jpegtran command (libjpeg-turbo) for step 2
"""
import argparse
import io
import json
import os
import shutil
import subprocess
import sys
import time
from multiprocessing import Pool

import numpy as np

QUALITIES = range(50, 96)
ARGS = None


def psnr_rgb(a, b):
    mse = float(np.mean((a.astype(np.int16) - b.astype(np.int16)) ** 2))
    return 99.0 if mse < 1e-9 else 10.0 * np.log10(255.0 ** 2 / mse)


def ssim_luma(a, b):
    import cv2
    a = cv2.cvtColor(a, cv2.COLOR_RGB2GRAY).astype(np.float32)
    b = cv2.cvtColor(b, cv2.COLOR_RGB2GRAY).astype(np.float32)
    blur = lambda x: cv2.GaussianBlur(x, (11, 11), 1.5)
    ma, mb = blur(a), blur(b)
    va, vb, cov = blur(a * a) - ma * ma, blur(b * b) - mb * mb, blur(a * b) - ma * mb
    c1, c2 = 6.5025, 58.5225
    return float((((2 * ma * mb + c1) * (2 * cov + c2)) / ((ma * ma + mb * mb + c1) * (va + vb + c2))).mean())


def decode(blob):
    from PIL import Image
    return np.asarray(Image.open(io.BytesIO(blob)).convert("RGB"))


def repack(blob):
    """Same pixels, smaller file. None when jpegtran is missing or fails."""
    if not ARGS.jpegtran:
        return None
    done = subprocess.run([ARGS.jpegtran, "-copy", "none", "-optimize", "-progressive"], input=blob, capture_output=True)
    return done.stdout if done.returncode == 0 and len(done.stdout) > 100 else None


def candidate_qualities(im, ref):
    """
    Qualities worth trying on the whole image, lowest first.

    Trying every quality on the whole image costs dozens of encodes per image. The quality of the first
    save shows up just as well on a small piece: the most detailed 320 px tile, cut on the JPEG block
    grid, is encoded at every quality, and only the qualities that come close to the floor there are
    returned. The floor itself is always checked on the whole image by the caller.
    """
    if ARGS.exhaustive:
        return list(QUALITIES)
    from PIL import Image, JpegImagePlugin
    h, w = ref.shape[:2]
    side = min(320, (h // 16) * 16, (w // 16) * 16)
    if side < 64:
        return list(QUALITIES)
    best, box = -1.0, None
    for y in sorted({0, ((h - side) // 32) * 16, ((h - side) // 16) * 16}):
        for x in sorted({0, ((w - side) // 32) * 16, ((w - side) // 16) * 16}):
            v = float(ref[y:y + side, x:x + side, 1].std())
            if v > best:
                best, box = v, (x, y)
    x, y = box
    tile = ref[y:y + side, x:x + side]
    tile_im = Image.fromarray(tile if im.mode == "RGB" else tile[..., 0])
    sampling = max(JpegImagePlugin.get_sampling(im), 0) if im.mode == "RGB" else 0
    picked = []
    for q in QUALITIES:
        buf = io.BytesIO()
        tile_im.save(buf, "JPEG", quality=q, subsampling=sampling)
        if psnr_rgb(tile, decode(buf.getvalue())) >= ARGS.psnr - 2.0:
            picked.append(q)
    return picked


def compact(blob, lossless_only=False):
    """(new bytes, what was done, quality or None, psnr, ssim) for one stored image."""
    from PIL import Image
    try:
        im = Image.open(io.BytesIO(blob))
        plain = im.format == "JPEG" and im.mode in ("RGB", "L") and im.getexif().get(0x0112, 1) == 1 and "icc_profile" not in im.info
    except Exception:
        return blob, "copied", None, 99.0, 1.0
    if not plain:
        return blob, "copied", None, 99.0, 1.0
    best = repack(blob)
    result = (best, "repacked", None, 99.0, 1.0) if best is not None and len(best) < len(blob) else (blob, "copied", None, 99.0, 1.0)
    if lossless_only:
        return result
    ref = np.asarray(im.convert("RGB"))

    if ARGS.max_side and max(im.size) > ARGS.max_side:
        import cv2
        s = ARGS.max_side / max(im.size)
        small = cv2.resize(ref, (max(1, round(im.size[0] * s)), max(1, round(im.size[1] * s))), interpolation=cv2.INTER_AREA)
        buf = io.BytesIO()
        Image.fromarray(small).save(buf, "JPEG", quality=ARGS.resized_quality, optimize=True, progressive=True, subsampling=2)
        out = buf.getvalue()
        got = decode(out)
        return out, "resized", ARGS.resized_quality, psnr_rgb(small, got), ssim_luma(small, got)

    for q in candidate_qualities(im, ref):
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=q, subsampling="keep")           # plain encode: only the fidelity matters here
        if 0.85 * buf.tell() >= len(result[0]):
            break                                                    # from here on the lossless repack is smaller
        got = decode(buf.getvalue())
        p = psnr_rgb(ref, got)
        if p < ARGS.psnr:
            continue
        s = ssim_luma(ref, got)
        if s < ARGS.ssim:
            continue
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=q, subsampling="keep", optimize=True, progressive=True)
        out = buf.getvalue()
        if not np.array_equal(decode(out), got):                      # entropy coding is lossless: this must hold
            p, s = psnr_rgb(ref, decode(out)), ssim_luma(ref, decode(out))
            if p < ARGS.psnr or s < ARGS.ssim:
                continue
        if len(out) < len(result[0]):
            result = (out, "reencoded", q, p, s)
        break
    return result


def do_shard(job):
    import pyarrow as pa
    import pyarrow.parquet as pq
    src, dst = job
    table = pq.read_table(src)
    images = table.column("image").to_pylist()
    new, stats = [], dict(file=os.path.relpath(dst, ARGS.output), rows=len(images), before=0, after=0,
                          reencoded=0, repacked=0, resized=0, copied=0, min_psnr=99.0, min_ssim=1.0, qualities={})
    lossless_only = stats["file"].split(os.sep)[0] in ARGS.lossless
    for item in images:
        blob = item["bytes"]
        out, what, q, p, s = compact(blob, lossless_only)
        new.append({"bytes": out, "path": item.get("path")})
        stats["before"] += len(blob); stats["after"] += len(out); stats[what] += 1
        stats["min_psnr"], stats["min_ssim"] = min(stats["min_psnr"], p), min(stats["min_ssim"], s)
        if q is not None:
            stats["qualities"][str(q)] = stats["qualities"].get(str(q), 0) + 1
    index = table.schema.get_field_index("image")
    table = table.set_column(index, table.schema.field("image"), pa.array(new, type=table.schema.field("image").type))
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    pq.write_table(table, dst + ".tmp", compression="snappy", row_group_size=len(images) or None)
    os.replace(dst + ".tmp", dst)
    return stats


def start(args):
    global ARGS
    ARGS = args


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("source")
    parser.add_argument("output")
    parser.add_argument("--psnr", type=float, default=48.0, help="Lowest accepted PSNR on RGB against the stored image, in dB")
    parser.add_argument("--ssim", type=float, default=0.995, help="Lowest accepted SSIM on luminance against the stored image")
    parser.add_argument("--lossless_splits", type=str, default="", help="Comma-separated splits whose pixels must not change")
    parser.add_argument("--max_side", type=int, default=0, help="Reduce larger images to this long side (0: never resize)")
    parser.add_argument("--resized_quality", type=int, default=92, help="JPEG quality of the images reduced by --max_side")
    parser.add_argument("--exhaustive", action="store_true", help="Try every quality on the whole image (several times slower)")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) - 2))
    args = parser.parse_args()
    args.lossless = {x for x in args.lossless_splits.split(",") if x}
    args.jpegtran = shutil.which("jpegtran")
    if not args.jpegtran:
        print("jpegtran not found: images that cannot be re-encoded within the floor are copied as they are", flush=True)
    if os.path.abspath(args.source) == os.path.abspath(args.output):
        sys.exit("source and output must be different folders")

    jobs, others = [], []
    for folder, _, files in os.walk(args.source):
        for name in sorted(files):
            src = os.path.join(folder, name)
            dst = os.path.join(args.output, os.path.relpath(src, args.source))
            (jobs if name.endswith(".parquet") else others).append((src, dst))
    for src, dst in others:
        if os.path.basename(src).startswith("."):
            continue
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copy2(src, dst)
    todo = [j for j in jobs if not os.path.exists(j[1])]              # a stopped run can be resumed
    print(f"{len(jobs)} shards ({len(jobs) - len(todo)} already done), {args.workers} workers", flush=True)

    report_path = os.path.join(args.output, "compact_report.json")
    report = json.load(open(report_path)) if os.path.exists(report_path) else dict(shards={})
    report["settings"] = dict(psnr=args.psnr, ssim=args.ssim, max_side=args.max_side, resized_quality=args.resized_quality,
                              lossless_splits=sorted(args.lossless))
    began = time.time()
    with Pool(args.workers, initializer=start, initargs=(args,)) as pool:
        for n, stats in enumerate(pool.imap_unordered(do_shard, sorted(todo, key=lambda j: -os.path.getsize(j[0]))), 1):
            report["shards"][stats["file"]] = stats
            json.dump(report, open(report_path, "w"), indent=1)
            print(f"[{n}/{len(todo)}] {stats['file']}: {stats['before'] / 1e6:.0f} -> {stats['after'] / 1e6:.0f} MB "
                  f"({100 * stats['after'] / max(stats['before'], 1):.0f}%), {time.time() - began:.0f}s", flush=True)

    shards = report["shards"].values()
    total = {k: sum(s[k] for s in shards) for k in ("rows", "before", "after", "reencoded", "repacked", "resized", "copied")}
    total["min_psnr"], total["min_ssim"] = min(s["min_psnr"] for s in shards), min(s["min_ssim"] for s in shards)
    report["total"] = total
    json.dump(report, open(report_path, "w"), indent=1)
    print(f"\n{total['rows']} images: {total['before'] / 1e9:.2f} GB -> {total['after'] / 1e9:.2f} GB "
          f"({100 * total['after'] / total['before']:.1f}%)", flush=True)
    print(f"re-encoded {total['reencoded']}, repacked without loss {total['repacked']}, resized {total['resized']}, "
          f"copied {total['copied']}; lowest PSNR {total['min_psnr']:.1f} dB, lowest SSIM {total['min_ssim']:.4f}", flush=True)
    if len(report["shards"]) != len(jobs):
        sys.exit(f"{len(jobs) - len(report['shards'])} shards missing from the report")


if __name__ == "__main__":
    main()
