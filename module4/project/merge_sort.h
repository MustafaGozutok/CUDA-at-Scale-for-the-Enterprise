#include <cstdlib>
#include <ctime>
#include <cstdio>
#include <iostream>
#include <string>
#include <tuple>
#include <cuda_runtime.h>

// Minimal replacement for the checkCudaErrors macro normally provided by
// the CUDA samples' <helper_cuda.h>. Aborts with a message on any CUDA error
// so the project builds without depending on the cuda-samples repo.
#define checkCudaErrors(call)                                                  \
  do {                                                                         \
    cudaError_t err = (call);                                                  \
    if (err != cudaSuccess) {                                                  \
      fprintf(stderr, "CUDA error at %s:%d code=%d \"%s\": %s\n", __FILE__,    \
              __LINE__, (int)err, #call, cudaGetErrorString(err));             \
      exit(EXIT_FAILURE);                                                      \
    }                                                                          \
  } while (0)

__host__ int *mergesort(int *data, long size, dim3 threadsPerBlock,
                        dim3 blocksPerGrid);
__host__ int *generateRandomLongArray(int numElements);
__host__ std::tuple<int *, int *, dim3 *, dim3 *>
allocateMemory(int *data, int numElements, dim3 threadsPerBlock,
               dim3 blocksPerGrid);
__host__ void printHostMemory(int *host_mem, int num_elments);
__host__ std::tuple<dim3, dim3, int> parseCommandLineArguments(int argc,
                                                               char **argv);

__global__ void gpu_mergesort(int *source, int *dest, long size, long width,
                              long slices, dim3 *threads, dim3 *blocks);
__device__ void gpu_bottomUpMerge(int *source, int *dest, long start,
                                  long middle, long end);
