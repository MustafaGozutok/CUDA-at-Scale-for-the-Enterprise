#!/usr/bin/env python3
"""Download the Berkeley BSDS300 image set and convert it to grayscale PGM.

The CUDA program in this project reads 8-bit binary (P5) PGM files. The public
BSDS300 dataset ships as JPEG photographs, so this one-time preparation step
downloads the archive, decodes each photo, converts it to grayscale, optionally
downscales it (to keep the committed repository small), and writes a `.pgm`
file into the input directory.

Dataset: Berkeley Segmentation Dataset (BSDS300), ~300 natural images.
  https://www2.eecs.berkeley.edu/Research/Projects/CS/vision/grouping/segbench/
Used here under its research/educational terms for a course assignment.

Usage:
  python scripts/prepare_dataset.py --out data/input --max-dim 256 --limit 200
"""

import argparse
import io
import os
import sys
import tarfile
import urllib.request

DATA_URL = (
    "https://www2.eecs.berkeley.edu/Research/Projects/CS/vision/"
    "grouping/segbench/BSDS300-images.tgz"
)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="data/input",
                        help="output directory for .pgm files")
    parser.add_argument("--max-dim", type=int, default=256,
                        help="downscale so the longest side is at most this "
                             "many pixels (0 = keep original size)")
    parser.add_argument("--limit", type=int, default=200,
                        help="maximum number of images to write (0 = all)")
    parser.add_argument("--cache", default="data/BSDS300-images.tgz",
                        help="where to cache the downloaded archive")
    return parser.parse_args()


def download(url, cache_path):
    if os.path.exists(cache_path) and os.path.getsize(cache_path) > 0:
        print(f"Using cached archive: {cache_path}")
        return
    os.makedirs(os.path.dirname(cache_path) or ".", exist_ok=True)
    print(f"Downloading {url}")
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req) as resp, open(cache_path, "wb") as out:
        out.write(resp.read())
    print(f"Saved {os.path.getsize(cache_path)} bytes to {cache_path}")


def main():
    args = parse_args()
    try:
        from PIL import Image
    except ImportError:
        sys.exit("error: Pillow is required. Install it with: pip install pillow")

    download(DATA_URL, args.cache)
    os.makedirs(args.out, exist_ok=True)

    written = 0
    with tarfile.open(args.cache, "r:gz") as tar:
        members = sorted(
            (m for m in tar.getmembers()
             if m.isfile() and m.name.lower().endswith(".jpg")),
            key=lambda m: m.name,
        )
        for member in members:
            if args.limit and written >= args.limit:
                break
            handle = tar.extractfile(member)
            if handle is None:
                continue
            img = Image.open(io.BytesIO(handle.read())).convert("L")
            if args.max_dim and max(img.size) > args.max_dim:
                scale = args.max_dim / max(img.size)
                new_size = (max(1, round(img.size[0] * scale)),
                            max(1, round(img.size[1] * scale)))
                img = img.resize(new_size, Image.LANCZOS)
            stem = os.path.splitext(os.path.basename(member.name))[0]
            out_path = os.path.join(args.out, f"img_{stem}.pgm")
            img.save(out_path, format="PPM")  # Pillow writes P5 for mode "L"
            written += 1

    print(f"Wrote {written} grayscale PGM image(s) to {args.out}/")
    if written == 0:
        sys.exit("error: no images were written; check the archive contents")


if __name__ == "__main__":
    main()
