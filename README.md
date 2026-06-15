# CUDA at Scale for the Enterprise

Coursework and assignments for the Coursera course **CUDA at Scale for the
Enterprise** (part of the GPU Programming specialization). Each module folder
contains a self-contained CUDA program with its own `Makefile` and `README`.

## Contents

| Folder | Topic | Highlights |
| --- | --- | --- |
| [`module2/`](module2/project) | Element-wise vector multiply `C = A * B` | CUDA kernel with a producer/consumer CSV harness and output validation |
| [`module3/`](module3/project) | Choosing a GPU device + running a kernel | Enumerates all CUDA devices, selects the best by SM count / compute capability, runs a SAXPY kernel |
| [`module3_2/`](module3_2/project) | CUDA streams & concurrency | Overlaps multiple kernels/copies across CUDA streams (`streams.cu`); notes in `STREAMS_NOTLARI.md` |
| [`module4/`](module4/project) | GPU merge sort | Parallel merge sort kernel with command-line configurable grid/block sizes |
| [`independent_project/`](independent_project/npp-image-batch) | **Capstone — GPU image-batch processor (NPP)** | Batch pipeline over hundreds of images using CUDA NPP + a custom kernel; see below |

## Independent project (capstone)

[`independent_project/npp-image-batch/`](independent_project/npp-image-batch) is
the graded "CUDA at Scale" independent project: a command-line tool that runs a
**Gaussian-denoise → Sobel-edge** pipeline across **200 images in a single
execution** using the CUDA **NPP** library plus a hand-written
gradient-magnitude kernel. It includes a CLI, `Makefile`/`run.sh`/`build.ps1`
build support, a dataset-preparation script, and committed proof-of-execution
artifacts (CSV metrics, run log, and a visual contact sheet). See its
[README](independent_project/npp-image-batch/README.md) and
[PROJECT_DESCRIPTION](independent_project/npp-image-batch/PROJECT_DESCRIPTION.md).

## Building

Each project builds independently. In general:

```bash
cd module3/project      # or any other project folder
make
```

The toolkit requirement is `nvcc` (CUDA Toolkit) and a CUDA-capable GPU. The
independent project additionally links the NPP libraries (handled by its
`Makefile`).
