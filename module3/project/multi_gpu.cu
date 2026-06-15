#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>

// Simple error-checking helper so any failed CUDA call is reported and stops
// the program.
#define CUDA_CHECK(call)                                                       \
  do {                                                                         \
    cudaError_t err = (call);                                                  \
    if (err != cudaSuccess) {                                                  \
      fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(err),     \
              __FILE__, __LINE__);                                             \
      exit(EXIT_FAILURE);                                                      \
    }                                                                          \
  } while (0)

// ---------------------------------------------------------------------------
// Kernel of choice: single-precision a*x + y (SAXPY).
//   Inputs : scalar a, vectors x and y, and the element count n
//   Output : y is overwritten in place with a*x + y
// Each thread handles one element, guarded so we never read/write past the end.
// ---------------------------------------------------------------------------
__global__ void saxpy(int n, float a, const float *x, float *y) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    y[i] = a * x[i] + y[i];
  }
}

// Based on
// https://cuda-programming.blogspot.com/2013/01/how-to-query-device-properties-and.html
int main() {
  int nDevices;

  cudaGetDeviceCount(&nDevices);
  printf("Number of GPU Devices: %d\n", nDevices);

  // You will need to track the minimum or maximum for one or more device
  // properties, so initialize them here
  int currentChosenDeviceNumber = -1; // Will not choose a device by default
  // We select the "most capable" device, using the multiprocessor count as the
  // primary metric and the compute capability (major.minor) as the tie-breaker.
  int maxMultiprocessors = -1;
  int bestComputeCapability = -1;

  for (int i = 0; i < nDevices; i++) {
    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, i);
    printf("Device Number: %d\n", i);
    printf("  Device name: %s\n", prop.name);
    printf("  Device Compute Major: %d Minor: %d\n", prop.major, prop.minor);
    printf("  Max Thread Dimensions: [%d][%d][%d]\n", prop.maxThreadsDim[0],
           prop.maxThreadsDim[1], prop.maxThreadsDim[2]);
    printf("  Max Threads Per Block: %d\n", prop.maxThreadsPerBlock);
    printf("  Number of Multiprocessors: %d\n", prop.multiProcessorCount);
    printf("  Device Clock Rate (KHz): %d\n", prop.clockRate);
    printf("  Memory Bus Width (bits): %d\n", prop.memoryBusWidth);
    printf("  Registers Per Block: %d\n", prop.regsPerBlock);
    printf("  Registers Per Multiprocessor: %d\n", prop.regsPerMultiprocessor);
    printf("  Shared Memory Per Block: %zu\n", prop.sharedMemPerBlock);
    printf("  Shared Memory Per Multiprocessor: %zu\n",
           prop.sharedMemPerMultiprocessor);
    printf("  Total Constant Memory (bytes): %zu\n", prop.totalConstMem);
    printf("  Total Global Memory (bytes): %zu\n", prop.totalGlobalMem);
    printf("  Warp Size: %d\n", prop.warpSize);
    printf("  Peak Memory Bandwidth (GB/s): %f\n\n",
           2.0 * prop.memoryClockRate * (prop.memoryBusWidth / 8) / 1.0e6);
    // You can set the current chosen device property based on tracked min/max
    // values
    int computeCapability = prop.major * 10 + prop.minor;
    if (prop.multiProcessorCount > maxMultiprocessors ||
        (prop.multiProcessorCount == maxMultiprocessors &&
         computeCapability > bestComputeCapability)) {
      maxMultiprocessors = prop.multiProcessorCount;
      bestComputeCapability = computeCapability;
      currentChosenDeviceNumber = i;
    }
  }

  // Print out the chosen device as below
  printf("The chosen GPU device has an index of: %d\n",
         currentChosenDeviceNumber);

  // If no CUDA-capable device was found there is nothing left to run.
  if (currentChosenDeviceNumber < 0) {
    printf(
        "No CUDA-capable GPU device is available, skipping kernel launch.\n");
    return 0;
  }

  // Direct all subsequent CUDA work to the device we just selected.
  CUDA_CHECK(cudaSetDevice(currentChosenDeviceNumber));
  printf("Running SAXPY (y = a*x + y) kernel on device %d\n",
         currentChosenDeviceNumber);

  // ---- Define the inputs ----------------------------------------------------
  const int N = 1 << 20; // 1,048,576 elements
  const float a = 2.0f;  // the scalar multiplier
  size_t bytes = N * sizeof(float);

  float *h_x = (float *)malloc(bytes);
  float *h_y = (float *)malloc(bytes);
  if (h_x == NULL || h_y == NULL) {
    fprintf(stderr, "Failed to allocate host vectors!\n");
    exit(EXIT_FAILURE);
  }
  for (int i = 0; i < N; i++) {
    h_x[i] = 1.0f; // x is all ones
    h_y[i] = 2.0f; // y is all twos  -> expected result 2*1 + 2 = 4
  }

  // ---- Allocate device memory and copy inputs over --------------------------
  float *d_x = NULL;
  float *d_y = NULL;
  CUDA_CHECK(cudaMalloc(&d_x, bytes));
  CUDA_CHECK(cudaMalloc(&d_y, bytes));
  CUDA_CHECK(cudaMemcpy(d_x, h_x, bytes, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_y, h_y, bytes, cudaMemcpyHostToDevice));

  // ---- Launch the kernel ----------------------------------------------------
  int threadsPerBlock = 256;
  int blocksPerGrid = (N + threadsPerBlock - 1) / threadsPerBlock;
  printf("CUDA kernel launch with %d blocks of %d threads\n", blocksPerGrid,
         threadsPerBlock);
  saxpy<<<blocksPerGrid, threadsPerBlock>>>(N, a, d_x, d_y);
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaDeviceSynchronize());

  // ---- Copy the output back and verify it -----------------------------------
  CUDA_CHECK(cudaMemcpy(h_y, d_y, bytes, cudaMemcpyDeviceToHost));

  float expected = a * 1.0f + 2.0f; // = 4.0
  float maxError = 0.0f;
  for (int i = 0; i < N; i++) {
    float err = fabsf(h_y[i] - expected);
    if (err > maxError)
      maxError = err;
  }
  printf("First output element y[0]: %f (expected %f)\n", h_y[0], expected);
  printf("Last output element y[%d]: %f (expected %f)\n", N - 1, h_y[N - 1],
         expected);
  printf("Maximum error across %d elements: %f\n", N, maxError);

  // ---- Clean up -------------------------------------------------------------
  CUDA_CHECK(cudaFree(d_x));
  CUDA_CHECK(cudaFree(d_y));
  free(h_x);
  free(h_y);

  return 0;
}
