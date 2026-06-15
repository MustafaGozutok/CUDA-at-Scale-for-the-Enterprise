#!/usr/bin/env bash
#
# One-shot convenience script: build the program, make sure a dataset exists,
# then process the entire batch and tee the console output to a log file.
#
# Usage: ./run.sh
set -euo pipefail
cd "$(dirname "$0")"

INPUT_DIR="${INPUT_DIR:-data/input}"
OUTPUT_DIR="${OUTPUT_DIR:-data/output}"
CSV="${CSV:-results/results.csv}"
MASK="${MASK:-5}"
THRESHOLD="${THRESHOLD:-64}"

echo ">> Building..."
make

if ! ls "$INPUT_DIR"/*.pgm >/dev/null 2>&1; then
  echo ">> No images found in $INPUT_DIR; preparing dataset..."
  python3 scripts/prepare_dataset.py --out "$INPUT_DIR" --max-dim 256 --limit 200
fi

mkdir -p results
echo ">> Processing batch..."
./image_batch --input "$INPUT_DIR" --output "$OUTPUT_DIR" --csv "$CSV" \
              --mask "$MASK" --threshold "$THRESHOLD" | tee results/run_log.txt
echo ">> Done. Metrics in $CSV, log in results/run_log.txt"
