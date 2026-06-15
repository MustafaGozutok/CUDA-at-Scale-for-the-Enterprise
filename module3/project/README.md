# Module 3 Assignment — Choosing a GPU Device and Running a Kernel

## Overview

This assignment extends the module's laboratory activity (`multi_gpu.cu`). The
program:

1. Enumerates every CUDA-capable device and prints its properties (all of the
   original lab print statements are preserved).
2. Adds logic to **choose** one device based on its properties.
3. Selects that device with `cudaSetDevice` and runs a **kernel of choice**
   (SAXPY) on it, with inputs and outputs defined below.

## Device-selection logic

While iterating over the devices we track two values:

- `maxMultiprocessors` — the largest `multiProcessorCount` seen so far.
- `bestComputeCapability` — the compute capability (`major*10 + minor`) used as a
  tie-breaker.

A device becomes the new choice if it has more multiprocessors than the current
best, or the same number of multiprocessors but a higher compute capability. The
index of the winner is stored in `currentChosenDeviceNumber` and printed with the
required line:

```
The chosen GPU device has an index of: <index>
```

The multiprocessor count is a good single proxy for raw throughput, and compute
capability breaks ties toward the more modern architecture.

## The kernel

The chosen kernel is **SAXPY** — single-precision `y = a*x + y`:

- **Inputs:** scalar `a = 2.0`, vector `x` (all ones) and vector `y` (all twos),
  with `N = 2^20 = 1,048,576` elements.
- **Output:** `y` is overwritten in place. Every element becomes
  `2.0*1.0 + 2.0 = 4.0`.

Each thread processes one element with a bounds check, launched as
`ceil(N/256)` blocks of 256 threads. After the kernel the result is copied back
to the host and verified by computing the maximum absolute error against the
expected value.

## Building and running

The provided `Makefile` targets a Linux CUDA install:

```
make build   # nvcc multi_gpu.cu -o multi_gpu.exe
make run     # ./multi_gpu.exe
make all     # clean + build + run
```

On a machine where the installed driver is older than the CUDA toolkit, compile
native code for your GPU's architecture to avoid PTX JIT issues, e.g.
`nvcc --std c++17 -arch=sm_86 multi_gpu.cu -o multi_gpu.exe`.

## Sample output

Verified on an NVIDIA GeForce RTX 3060 Laptop GPU (compute 8.6, 30 SMs):

```
Number of GPU Devices: 1
Device Number: 0
  Device name: NVIDIA GeForce RTX 3060 Laptop GPU
  Device Compute Major: 8 Minor: 6
  ...
  Number of Multiprocessors: 30
  ...
The chosen GPU device has an index of: 0
Running SAXPY (y = a*x + y) kernel on device 0
CUDA kernel launch with 4096 blocks of 256 threads
First output element y[0]: 4.000000 (expected 4.000000)
Last output element y[1048575]: 4.000000 (expected 4.000000)
Maximum error across 1048576 elements: 0.000000
```
