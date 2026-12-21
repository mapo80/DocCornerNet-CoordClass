"""Index of a local tar (untrusted: headers only, nothing extracted): name, data offset, size, JPEG width, height, EXIF
orientation of every .jpg (read from its first 256 KB). The index of images.tar of MIDV-Holo is data/midvholo/images_tar_index.tsv.gz
(made with this script from the whole file, 2026-12-21): rebuild.py reads the frames of the batch by byte range with it.
usage: python3 -I tarindex.py TAR OUT_TSV"""
import struct
import sys
import tarfile


def jpeg_info(b):
    if b[:2] != b"\xff\xd8":
        return None, None, None
    i, orient = 2, None
    while i + 4 < len(b):
        if b[i] != 0xFF:
            i += 1
            continue
        m = b[i + 1]
        if m in (0xD8, 0x01, 0xFF) or 0xD0 <= m <= 0xD7:
            i += 1 if m == 0xFF else 2
            continue
        L = struct.unpack(">H", b[i + 2:i + 4])[0]
        seg = b[i + 4:i + 2 + L]
        if m == 0xE1 and seg[:6] == b"Exif\0\0" and orient is None:
            t = seg[6:]
            e = "<" if t[:2] == b"II" else ">"
            try:
                ifd = struct.unpack(e + "I", t[4:8])[0]
                n = struct.unpack(e + "H", t[ifd:ifd + 2])[0]
                for k in range(n):
                    ent = t[ifd + 2 + 12 * k: ifd + 14 + 12 * k]
                    if struct.unpack(e + "H", ent[:2])[0] == 0x112:
                        orient = struct.unpack(e + "H", ent[8:10])[0]
            except Exception:
                pass
        if m in (0xC0, 0xC1, 0xC2):
            h, w = struct.unpack(">HH", seg[1:5])
            return w, h, orient
        i += 2 + L
    return None, None, orient


def main(path, out):
    n = 0
    with open(path, "rb") as raw, tarfile.open(fileobj=raw, mode="r:") as tf, open(out, "w") as fo:
        for m in tf:
            if not m.isfile():
                continue
            w = h = o = ""
            if m.name.lower().endswith(".jpg"):
                raw.seek(m.offset_data)
                w, h, o = jpeg_info(raw.read(min(m.size, 262144)))
            fo.write(f"{m.name}\t{m.offset_data}\t{m.size}\t{w}\t{h}\t{o if o is not None else ''}\n")
            n += 1
            if n % 5000 == 0:
                print(n, m.name, flush=True)
    print("files", n)


if __name__ == "__main__":
    main(*sys.argv[1:3])
