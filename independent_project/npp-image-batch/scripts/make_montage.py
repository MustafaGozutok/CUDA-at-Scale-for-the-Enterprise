#!/usr/bin/env python3
"""Build a visual contact sheet from the pipeline's PGM outputs.

Each row shows one image as: original -> Gaussian-denoised -> Sobel edge map.
The result is saved as a single PNG used as proof-of-execution in the README.

Usage:
  python scripts/make_montage.py --count 6 --out results/montage.png
"""

import argparse
import glob
import os

from PIL import Image, ImageDraw


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", default="data/input")
    p.add_argument("--output", default="data/output")
    p.add_argument("--out", default="results/montage.png")
    p.add_argument("--count", type=int, default=6)
    p.add_argument("--cell", type=int, default=200,
                   help="thumbnail size (longest side)")
    return p.parse_args()


def thumb(path, cell):
    img = Image.open(path).convert("L")
    img.thumbnail((cell, cell))
    return img


def main():
    args = parse_args()
    inputs = sorted(glob.glob(os.path.join(args.input, "*.pgm")))
    if not inputs:
        raise SystemExit(f"no inputs found in {args.input}")

    # Spread the sample across the dataset instead of taking the first N.
    step = max(1, len(inputs) // args.count)
    picks = inputs[::step][:args.count]

    cell, pad, label_h = args.cell, 8, 22
    cols, rows = 3, len(picks)
    sheet_w = cols * cell + (cols + 1) * pad
    sheet_h = rows * cell + (rows + 1) * pad + label_h
    sheet = Image.new("L", (sheet_w, sheet_h), 255)
    draw = ImageDraw.Draw(sheet)
    titles = ["original", "denoised (NPP Gauss)", "edges (Sobel + kernel)"]
    for c, t in enumerate(titles):
        draw.text((pad + c * (cell + pad) + 4, 4), t, fill=0)

    for r, in_path in enumerate(picks):
        stem = os.path.splitext(os.path.basename(in_path))[0]
        triple = [
            in_path,
            os.path.join(args.output, f"{stem}_blur.pgm"),
            os.path.join(args.output, f"{stem}_edge.pgm"),
        ]
        for c, path in enumerate(triple):
            if not os.path.exists(path):
                continue
            img = thumb(path, cell)
            x = pad + c * (cell + pad)
            y = label_h + pad + r * (cell + pad)
            sheet.paste(img, (x, y))

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    sheet.save(args.out)
    print(f"Wrote montage with {rows} rows to {args.out}")


if __name__ == "__main__":
    main()
