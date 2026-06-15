# Project Description

*(This is the short text description for the assignment submission. The
repository README contains full build/run instructions.)*

## Purpose

I built a GPU-accelerated **batch image-processing pipeline** that applies a
classic computer-vision edge-detection workflow to a large number of images in
a single program execution. The goal was to exercise the **CUDA NPP** library
"at scale" — one run processes an entire directory of images — and to combine
NPP primitives with a custom CUDA kernel of my own.

For the committed results the program processed **200 grayscale images
(8.76 megapixels total)** from the Berkeley BSDS300 dataset in one execution,
with zero failures, at roughly **45 megapixels/second** of GPU throughput.

## What it does (algorithms & kernels)

For each image, entirely on the GPU:

1. **Gaussian denoising** to suppress noise — NPP `nppiFilterGaussBorder`.
2. **Sobel gradients** in x and y (8-bit → signed 16-bit) — NPP
   `nppiFilterSobelHorizBorder` / `nppiFilterSobelVertBorder`.
3. **Gradient magnitude** `min(255, sqrt(gx² + gy²))` — a **custom CUDA kernel**
   I wrote (`SobelMagnitudeKernel`), which fuses the two gradient images into
   the final edge map.
4. **Mean-intensity statistics** for the source and edge images — NPP
   `nppiMean` — plus an edge-density percentage against a configurable
   threshold.

A single CUDA stream and `NppStreamContext` are created once and reused for
every image, which is the recommended pattern for high-throughput batch work.
The program is a real CLI: it takes `--input`, `--output`, `--csv`, `--mask`,
`--threshold`, `--limit`, and `--no-images` arguments, scans the input
directory, writes a denoised image and an edge map per input, and logs
per-image metrics (size, mean intensity, edge density, GPU milliseconds) to CSV.

## Results and what I observed

* The edge maps clearly track real structure in the photographs (the contact
  sheet in `results/montage.png` shows original → denoised → edges).
* Edge density varied widely across the dataset, from ~3% to ~64% of pixels,
  which is a sensible quantitative signal of how "busy" each image is.
* Per-image GPU time was ~0.4 ms median, but the **first** image cost ~23 ms.
  That gap is the one-time CUDA context / module-load cost; reusing the stream
  context kept every subsequent image cheap.

## Challenges / lessons learned

* **CUDA 13 dropped the legacy non-`_Ctx` NPP functions** and
  `nppGetStreamContext()`. I had to switch every call to the `_Ctx` form and
  populate the `NppStreamContext` struct manually from device properties.
* My custom kernel initially failed at launch with *"the provided PTX was
  compiled with an unsupported toolchain"* because the binary shipped only PTX
  and the installed driver was older than the toolkit. Compiling **native SASS**
  for the GPU's architecture (`-gencode .../code=sm_86`) fixed it. NPP's own
  calls worked the whole time because NPP ships precompiled SASS — a good
  debugging clue.
* NPP's `Mean` writes its scalar result into **device** memory, so the result
  pointer has to be a `cudaMalloc`'d value copied back to the host; using a host
  pointer there is a silent trap.

## Tools

CUDA 13.2 (nvcc) + NPP, C++17, tested on an NVIDIA RTX 3060 (compute 8.6).
Build via `make` (Linux) or `build.ps1` (Windows); Python + Pillow are used only
by the optional dataset-prep and montage scripts.
