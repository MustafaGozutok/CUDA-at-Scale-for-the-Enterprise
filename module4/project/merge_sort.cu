#include "merge_sort.h"

#define min(a, b) (a < b ? a : b)
// Based on https://github.com/kevin-albert/cuda-mergesort/blob/master/mergesort.cu

__host__ std::tuple<dim3, dim3, int> parseCommandLineArguments(int argc, char** argv)
{
    int numElements = 32;
    dim3 threadsPerBlock;
    dim3 blocksPerGrid;

    threadsPerBlock.x = 32;
    threadsPerBlock.y = 1;
    threadsPerBlock.z = 1;

    blocksPerGrid.x = 8;
    blocksPerGrid.y = 1;
    blocksPerGrid.z = 1;

    for (int i = 1; i < argc; i++) {
        if (argv[i][0] == '-' && argv[i][1] && !argv[i][2]) {
            char arg = argv[i][1];
            unsigned int* toSet = 0;
            switch(arg) {
                case 'x':
                    toSet = &threadsPerBlock.x;
                    break;
                case 'y':
                    toSet = &threadsPerBlock.y;
                    break;
                case 'z':
                    toSet = &threadsPerBlock.z;
                    break;
                case 'X':
                    toSet = &blocksPerGrid.x;
                    break;
                case 'Y':
                    toSet = &blocksPerGrid.y;
                    break;
                case 'Z':
                    toSet = &blocksPerGrid.z;
                    break;
                case 'n':
                    i++;
                    numElements = std::stoi(argv[i]);
                    break;
            }
            if (toSet) {
                i++;
                *toSet = (unsigned int) strtol(argv[i], 0, 10);
            }
        }
    }
    return {threadsPerBlock, blocksPerGrid, numElements};
}

__host__ int *generateRandomLongArray(int numElements)
{
    // Generate a random array of integers of size numElements.
    // Element type is int so it matches the %d used by printHostMemory.
    // Allocate host memory for the array, seed the RNG once, then fill it.
    int *randomLongs = (int *) malloc(numElements * sizeof(int));

    srand((unsigned int) time(NULL));
    for (int i = 0; i < numElements; i++)
    {
        randomLongs[i] = (int) (rand() % (numElements * 10));
    }

    return randomLongs;
}

__host__ void printHostMemory(int *host_mem, int num_elments)
{
    // Output results
    for(int i = 0; i < num_elments; i++)
    {
        printf("%d ",host_mem[i]);
    }
    printf("\n");
}

__host__ int main(int argc, char** argv)
{

    auto[threadsPerBlock, blocksPerGrid, numElements] = parseCommandLineArguments(argc, argv);

    int *data = generateRandomLongArray(numElements);

    printf("Unsorted data: ");
    printHostMemory(data, numElements);

    data = mergesort(data, numElements, threadsPerBlock, blocksPerGrid);

    printf("Sorted data: ");
    printHostMemory(data, numElements);
}

__host__ std::tuple <int* ,int* ,dim3* ,dim3*> allocateMemory(int* data, int numElements, dim3 threadsPerBlock, dim3 blocksPerGrid)
{
    //
    // Allocate two arrays on the GPU
    // we switch back and forth between them during the sort
    //
    int* D_data;
    int* D_swp;
    dim3* D_threads;
    dim3* D_blocks;

    // Actually allocate the two arrays
    checkCudaErrors(cudaMalloc((void**) &D_data, numElements * sizeof(int)));
    checkCudaErrors(cudaMalloc((void**) &D_swp,  numElements * sizeof(int)));

    // Copy from our input list into the first array
    checkCudaErrors(cudaMemcpy(D_data, data, numElements * sizeof(int), cudaMemcpyHostToDevice));

    // Copy the thread / block info to the GPU as well
    checkCudaErrors(cudaMalloc((void**) &D_threads, sizeof(dim3)));
    checkCudaErrors(cudaMalloc((void**) &D_blocks,  sizeof(dim3)));

    checkCudaErrors(cudaMemcpy(D_threads, &threadsPerBlock, sizeof(dim3), cudaMemcpyHostToDevice));
    checkCudaErrors(cudaMemcpy(D_blocks,  &blocksPerGrid,   sizeof(dim3), cudaMemcpyHostToDevice));

    return {D_data, D_swp, D_threads, D_blocks};
}

__host__ int* mergesort(int* data, long size, dim3 threadsPerBlock, dim3 blocksPerGrid) {

    auto[D_data, D_swp, D_threads, D_blocks] =
        allocateMemory(data, size, threadsPerBlock, blocksPerGrid);

    int* A = D_data;
    int* B = D_swp;

    long nThreads = threadsPerBlock.x * threadsPerBlock.y * threadsPerBlock.z *
                    blocksPerGrid.x * blocksPerGrid.y * blocksPerGrid.z;

    // Initialize timing metrics using CUDA events
    cudaEvent_t startEvent, stopEvent;
    checkCudaErrors(cudaEventCreate(&startEvent));
    checkCudaErrors(cudaEventCreate(&stopEvent));
    checkCudaErrors(cudaEventRecord(startEvent, 0));

    //
    // Slice up the list and give pieces of it to each thread, letting the pieces grow
    // bigger and bigger until the whole list is sorted
    //
    for (int width = 2; width < (size << 1); width <<= 1) {
        long slices = size / ((nThreads) * width) + 1;

        // Actually call the kernel
        gpu_mergesort<<<blocksPerGrid, threadsPerBlock>>>(A, B, size, width, slices, D_threads, D_blocks);
        checkCudaErrors(cudaGetLastError());
        checkCudaErrors(cudaDeviceSynchronize());

        // Switch the input / output arrays instead of copying them around
        A = A == D_data ? D_swp : D_data;
        B = B == D_data ? D_swp : D_data;
    }

    // Stop timing and compute the elapsed kernel execution time
    checkCudaErrors(cudaEventRecord(stopEvent, 0));
    checkCudaErrors(cudaEventSynchronize(stopEvent));
    float elapsedMilliseconds = 0.0f;
    checkCudaErrors(cudaEventElapsedTime(&elapsedMilliseconds, startEvent, stopEvent));

    // After the final swap, A points at the array holding the fully sorted data.
    // Copy it back into the host array so it can be printed by main().
    checkCudaErrors(cudaMemcpy(data, A, size * sizeof(int), cudaMemcpyDeviceToHost));

    // Calculate and print to stdout kernel execution time
    printf("Kernel execution time: %f ms\n", elapsedMilliseconds);

    // Free the GPU memory
    checkCudaErrors(cudaEventDestroy(startEvent));
    checkCudaErrors(cudaEventDestroy(stopEvent));
    checkCudaErrors(cudaFree(D_data));
    checkCudaErrors(cudaFree(D_swp));
    checkCudaErrors(cudaFree(D_threads));
    checkCudaErrors(cudaFree(D_blocks));

    return data;
}

// GPU helper function
// calculate the id of the current thread
__device__ unsigned int getIdx(dim3* threads, dim3* blocks) {
    int x;
    return threadIdx.x +
           threadIdx.y * (x  = threads->x) +
           threadIdx.z * (x *= threads->y) +
           blockIdx.x  * (x *= threads->z) +
           blockIdx.y  * (x *= blocks->z) +
           blockIdx.z  * (x *= blocks->y);
}

//
// Perform a full mergesort on our section of the data.
//
__global__ void gpu_mergesort(int* source, int* dest, long size, long width, long slices, dim3* threads, dim3* blocks) {
    unsigned int idx = getIdx(threads, blocks);
    // start is the index of the first element this thread's first slice is responsible for.
    // middle and end are computed inside the loop, one slice at a time.
    long start = width * idx * slices,
         middle,
         end;

    for (long slice = 0; slice < slices; slice++) {
        // Break from loop when the start variable is >= size of the input array
        if (start >= size)
            break;

        // Set middle to be the minimum of the middle index (start + 1/2 width) and the size of the input array
        middle = min(start + (width >> 1), size);

        // Set end to the minimum of the end index (start + width) and the size of the input array
        end = min(start + width, size);

        // Perform bottom up merge given the two available arrays and the start, middle, and end variables
        gpu_bottomUpMerge(source, dest, start, middle, end);

        // Increase the start index by the width of the current data window
        start += width;
    }
}

//
// Finally, sort something gets called by gpu_mergesort() for each slice
// Note that the pseudocode below is not necessarily 100% complete you may want to review the merge sort algorithm.
//
__device__ void gpu_bottomUpMerge(int* source, int* dest, long start, long middle, long end) {
    long i = start;
    long j = middle;

    // Iterate over every index in the [start, end) output window
    for (long k = start; k < end; k++) {
        // if i is before the middle index and (j is the final index or the value at i < the value at j)
        if (i < middle && (j >= end || source[i] < source[j])) {
            // set the value in the destination array at index k to the value at index i in the source array
            dest[k] = source[i];

            // increment i
            i++;
        } else {
            // set the value in the destination array at index k to the value at index j in the source array
            dest[k] = source[j];

            // increment j
            j++;
        }
    }
}
