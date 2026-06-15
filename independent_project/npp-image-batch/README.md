# GPU Image-Batch Processor (CUDA NPP)

A command-line tool that runs a multi-stage **image-processing pipeline on the
GPU** across **hundreds of images in a single execution**, using the CUDA
**NPP** (NVIDIA Performance Primitives) library together with one hand-written
CUDA kernel.

Submitted for the *CUDA at Scale for the Enterprise* independent project.

For every grayscale image the program performs, entirely on the device:

```
  input image ──▶ Gaussian denoise ──▶ Sobel ∂x , ∂y ──▶ gradient magnitude ──▶ edge map
                 (NPP FilterGauss)   (NPP FilterSobel)   (custom CUDA kernel)
                        │                                                         │
                        └────────────────▶ mean intensity stats (NPP Mean) ◀──────┘
```

It then writes the denoised image and the edge map back to disk and records
per-image metrics (dimensions, mean intensity, edge density, GPU time) to a CSV
file.

![Pipeline contact sheet: original → denoised → edges](results/montage.png)

*Six images from the 200-image batch: original (left), NPP Gaussian-denoised
(middle), and the Sobel + custom-kernel edge map (right).*

---

## Why this counts as "at scale"

A single run of the program processes the whole input directory. The committed
results come from one execution over **200 images / 8.76 megapixels**:

| Metric | Value |
| --- | --- |
| Images processed in one run | 200 (0 failed) |
| Total pixels | 8,755,200 (8.76 MP) |
| Total GPU compute time | ~0.18 s |
| Median GPU time per image | 0.40 ms |
| GPU throughput | ~45 MP/s |

Full console output is in [results/run_log.txt](results/run_log.txt) and the
per-image table is in [results/results.csv](results/results.csv).

---

## Repository layout

```
npp-image-batch/
├── src/
│   ├── pgm_image.h / .cpp      # binary PGM (P5) reader/writer (host)
│   ├── image_pipeline.h / .cu  # NPP pipeline + custom magnitude kernel
│   └── main.cpp                # CLI, directory scan, batch loop, CSV, timing
├── scripts/
│   ├── prepare_dataset.py      # download BSDS300 → grayscale PGM
│   └── make_montage.py         # build the contact-sheet proof image
├── data/
│   ├── input/                  # 200 grayscale .pgm inputs
│   └── output/                 # 400 results (_blur.pgm + _edge.pgm)
├── results/
│   ├── results.csv             # per-image metrics from the committed run
│   ├── run_log.txt             # console log from the committed run
│   └── montage.png             # visual proof (contact sheet)
├── Makefile                    # Linux/lab build + run targets
├── run.sh                      # build → ensure data → process → log
├── build.ps1                   # Windows (MSVC + nvcc) build helper
└── README.md
```

---

## Requirements

* CUDA Toolkit 11.4+ (developed and tested with **CUDA 13.2**), which provides
  `nvcc` and the NPP libraries.
* A CUDA-capable GPU. Tested on an **NVIDIA RTX 3060 (compute 8.6)**.
* A host C++17 compiler (GCC/Clang on Linux, MSVC Build Tools on Windows).
* Python 3 with [Pillow](https://pypi.org/project/pillow/) — **only** for the
  optional dataset-preparation and montage scripts, not for the program itself.

---

## Build

### Linux / Coursera lab

```bash
make                 # builds ./image_batch
# or build for one specific GPU architecture:
make CUDA_ARCH=sm_75
```

### Windows

```powershell
.\build.ps1          # finds MSVC via vswhere, then runs nvcc
```

The default build emits native SASS for `sm_75`, `sm_80`, `sm_86`, `sm_89` plus
PTX, so the binary runs on a range of GPUs. (Native SASS matters: if only PTX is
embedded and the driver is older than the toolkit, JIT fails with *"the provided
PTX was compiled with an unsupported toolchain"* — see *Lessons learned*.)

---

## Get the dataset

The input images are committed to the repo, so you can run immediately. To
regenerate or expand the dataset:

```bash
python3 scripts/prepare_dataset.py --out data/input --max-dim 256 --limit 200
# or:  make data
```

This downloads the **Berkeley BSDS300** image set, converts each photo to 8-bit
grayscale, downscales it, and writes a `.pgm` file.

---

## Run

```bash
# process the whole input directory in one execution
./image_batch --input data/input --output data/output --csv results/results.csv

# or use the all-in-one helper (build → data → run → log)
./run.sh
```

### Command-line options

| Option | Default | Description |
| --- | --- | --- |
| `--input <dir>` | `data/input` | Directory of input `.pgm` images |
| `--output <dir>` | `data/output` | Directory for `_blur.pgm` / `_edge.pgm` outputs |
| `--csv <file>` | `results/results.csv` | Per-image metrics file |
| `--mask <3\|5\|7\|9\|11>` | `5` | Gaussian window size |
| `--threshold <0-255>` | `64` | Edge magnitude cutoff for the edge-pixel % metric |
| `--limit <N>` | all | Process at most N images |
| `--no-images` | off | Compute metrics only; skip writing output images |
| `--help` | | Show usage |

### Output

* `data/output/<name>_blur.pgm` — Gaussian-denoised image.
* `data/output/<name>_edge.pgm` — Sobel gradient-magnitude edge map.
* `results/results.csv` — one row per image:

  ```
  filename,width,height,mean_input,mean_edge,edge_pixel_pct,gpu_ms
  ```

---

## How it works

`GpuImageProcessor` (in [src/image_pipeline.cu](src/image_pipeline.cu)) builds a
CUDA stream and an `NppStreamContext` **once** and reuses them for every image —
the recommended pattern for batch workloads. Per image it:

1. **Uploads** the host image to pitched device memory (`nppiMalloc` +
   `cudaMemcpy2D`).
2. **Gaussian denoise** — `nppiFilterGaussBorder_8u_C1R_Ctx` with replicate
   borders.
3. **Sobel gradients** — `nppiFilterSobelHorizBorder_8u16s_C1R_Ctx` and the
   vertical variant produce signed 16-bit ∂x / ∂y images.
4. **Gradient magnitude** — a custom kernel, `SobelMagnitudeKernel`, computes
   `min(255, sqrt(gx² + gy²))` into the 8-bit edge map. This is the project's
   own kernel; everything else is NPP.
5. **Statistics** — `nppiMean_8u_C1R_Ctx` computes mean intensity of the source
   and edge images; the edge-pixel percentage is counted against `--threshold`.
6. **Times** the GPU work with CUDA events and **downloads** the results.

The public header exposes no CUDA/NPP types (PIMPL), so the CLI driver
(`main.cpp`) compiles without the toolkit headers.

---

## Lessons learned

* **CUDA 13 removed the legacy non-`_Ctx` NPP entry points.** Only the
  stream-context variants (e.g. `nppiFilterGaussBorder_8u_C1R_Ctx`) are
  exported, and `nppGetStreamContext()` is gone — the `NppStreamContext` must be
  filled by hand from `cudaGetDeviceProperties`. This is actually the better API
  because it makes the stream explicit.
* **PTX-only binaries fail on a driver older than the toolkit.** The custom
  kernel initially threw *"the provided PTX was compiled with an unsupported
  toolchain"* until it was compiled to native SASS (`-gencode .../code=sm_86`).
  NPP shipped precompiled SASS, which is why its calls worked while my kernel
  did not — a useful clue.
* **The first image pays a one-time cost.** It takes ~23 ms (CUDA context /
  module load) versus a ~0.4 ms median afterwards; reusing the stream context
  keeps the steady-state per-image cost dominated by the actual filtering and
  the variable-size device allocations.
* **NPP `Mean` writes its result to device memory**, so the result pointer must
  be a `cudaMalloc`'d `Npp64f` that is copied back — passing a host pointer is a
  silent correctness trap.

---

## Dataset attribution

Images are from the **Berkeley Segmentation Dataset (BSDS300)**, D. Martin et
al., UC Berkeley Computer Vision Group, used here for educational/research
purposes. See
<https://www2.eecs.berkeley.edu/Research/Projects/CS/vision/grouping/segbench/>.
The committed `.pgm` files are grayscale, downscaled derivatives produced by
`scripts/prepare_dataset.py`.
