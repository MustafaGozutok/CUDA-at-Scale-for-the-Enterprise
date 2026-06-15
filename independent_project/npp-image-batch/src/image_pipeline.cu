#include "image_pipeline.h"

#include <cuda_runtime.h>
#include <npp.h>

#include <sstream>
#include <stdexcept>
#include <vector>

namespace npp_batch {
namespace {

// Converts a CUDA error into false + message; used via the CUDA_OK macro.
bool CudaFailed(cudaError_t status, const char* what, std::string* error) {
  if (status == cudaSuccess) return false;
  std::ostringstream os;
  os << "CUDA error in " << what << ": " << cudaGetErrorString(status);
  *error = os.str();
  return true;
}

// Converts an NPP status into false + message; used via the NPP_OK macro.
bool NppFailed(NppStatus status, const char* what, std::string* error) {
  if (status == NPP_SUCCESS) return false;
  std::ostringstream os;
  os << "NPP error in " << what << ": status " << static_cast<int>(status);
  *error = os.str();
  return true;
}

#define CUDA_OK(call)                                  \
  do {                                                 \
    if (CudaFailed((call), #call, error)) return false; \
  } while (0)

#define NPP_OK(call)                                  \
  do {                                                \
    if (NppFailed((call), #call, error)) return false; \
  } while (0)

// Maps a user-supplied odd window size to the matching NPP mask enum.
bool MapGaussMask(int window, NppiMaskSize* mask) {
  switch (window) {
    case 3: *mask = NPP_MASK_SIZE_3_X_3; return true;
    case 5: *mask = NPP_MASK_SIZE_5_X_5; return true;
    case 7: *mask = NPP_MASK_SIZE_7_X_7; return true;
    case 9: *mask = NPP_MASK_SIZE_9_X_9; return true;
    case 11: *mask = NPP_MASK_SIZE_11_X_11; return true;
    default: return false;
  }
}

// Combines the two signed Sobel gradient images into an unsigned 8-bit
// gradient-magnitude image: out = min(255, sqrt(gx^2 + gy^2)). This is the
// project's hand-written kernel; everything else uses NPP primitives.
__global__ void SobelMagnitudeKernel(const Npp16s* gx, int gx_step_bytes,
                                     const Npp16s* gy, int gy_step_bytes,
                                     Npp8u* out, int out_step_bytes, int width,
                                     int height) {
  const int x = blockIdx.x * blockDim.x + threadIdx.x;
  const int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= width || y >= height) return;

  const Npp16s* gx_row =
      reinterpret_cast<const Npp16s*>(reinterpret_cast<const char*>(gx) +
                                      y * gx_step_bytes);
  const Npp16s* gy_row =
      reinterpret_cast<const Npp16s*>(reinterpret_cast<const char*>(gy) +
                                      y * gy_step_bytes);
  const float fx = static_cast<float>(gx_row[x]);
  const float fy = static_cast<float>(gy_row[x]);
  float magnitude = sqrtf(fx * fx + fy * fy);
  if (magnitude > 255.0f) magnitude = 255.0f;

  Npp8u* out_row =
      reinterpret_cast<Npp8u*>(reinterpret_cast<char*>(out) +
                               y * out_step_bytes);
  out_row[x] = static_cast<Npp8u>(magnitude + 0.5f);
}

}  // namespace

// Holds every reusable GPU resource for the lifetime of the processor.
class GpuImageProcessor::Impl {
 public:
  NppStreamContext ctx{};
  cudaStream_t stream = nullptr;
  cudaEvent_t start = nullptr;
  cudaEvent_t stop = nullptr;
  std::string description;
};

GpuImageProcessor::GpuImageProcessor() : impl_(new Impl) {
  int device = 0;
  if (cudaSetDevice(device) != cudaSuccess) {
    throw std::runtime_error("no CUDA device available");
  }
  cudaDeviceProp props;
  if (cudaGetDeviceProperties(&props, device) != cudaSuccess) {
    throw std::runtime_error("cudaGetDeviceProperties failed");
  }
  if (cudaStreamCreate(&impl_->stream) != cudaSuccess ||
      cudaEventCreate(&impl_->start) != cudaSuccess ||
      cudaEventCreate(&impl_->stop) != cudaSuccess) {
    throw std::runtime_error("failed to create CUDA stream/events");
  }

  // CUDA 13 removed nppGetStreamContext(), so fill the context by hand.
  NppStreamContext& c = impl_->ctx;
  c.hStream = impl_->stream;
  c.nCudaDeviceId = device;
  c.nMultiProcessorCount = props.multiProcessorCount;
  c.nMaxThreadsPerMultiProcessor = props.maxThreadsPerMultiProcessor;
  c.nMaxThreadsPerBlock = props.maxThreadsPerBlock;
  c.nSharedMemPerBlock = props.sharedMemPerBlock;
  c.nCudaDevAttrComputeCapabilityMajor = props.major;
  c.nCudaDevAttrComputeCapabilityMinor = props.minor;
  cudaStreamGetFlags(impl_->stream, &c.nStreamFlags);

  std::ostringstream os;
  os << props.name << " (compute capability " << props.major << '.'
     << props.minor << ", " << props.multiProcessorCount << " SMs)";
  impl_->description = os.str();
}

GpuImageProcessor::~GpuImageProcessor() {
  if (impl_->start) cudaEventDestroy(impl_->start);
  if (impl_->stop) cudaEventDestroy(impl_->stop);
  if (impl_->stream) cudaStreamDestroy(impl_->stream);
}

const std::string& GpuImageProcessor::device_description() const {
  return impl_->description;
}

bool GpuImageProcessor::Process(const GrayImage& input,
                                const PipelineParams& params,
                                GrayImage* blurred, GrayImage* edges,
                                ImageStats* stats, std::string* error) {
  if (input.empty()) {
    *error = "input image is empty";
    return false;
  }
  NppiMaskSize gauss_mask;
  if (!MapGaussMask(params.gauss_mask, &gauss_mask)) {
    *error = "gauss_mask must be one of {3,5,7,9,11}";
    return false;
  }

  const int width = input.width;
  const int height = input.height;
  const NppiSize roi = {width, height};
  const NppiPoint offset = {0, 0};
  NppStreamContext& ctx = impl_->ctx;

  // ---- Device allocations (pitched, NPP-aligned). -----------------------
  int src_step = 0, blur_step = 0, edge_step = 0, gx_step = 0, gy_step = 0;
  Npp8u* d_src = nppiMalloc_8u_C1(width, height, &src_step);
  Npp8u* d_blur = nppiMalloc_8u_C1(width, height, &blur_step);
  Npp8u* d_edge = nppiMalloc_8u_C1(width, height, &edge_step);
  Npp16s* d_gx = nppiMalloc_16s_C1(width, height, &gx_step);
  Npp16s* d_gy = nppiMalloc_16s_C1(width, height, &gy_step);
  Npp64f* d_mean = nullptr;
  Npp8u* d_scratch = nullptr;

  // Single cleanup path for every early return below.
  auto release = [&]() {
    nppiFree(d_src);
    nppiFree(d_blur);
    nppiFree(d_edge);
    nppiFree(d_gx);
    nppiFree(d_gy);
    cudaFree(d_mean);
    cudaFree(d_scratch);
  };

  if (!d_src || !d_blur || !d_edge || !d_gx || !d_gy) {
    *error = "nppiMalloc failed (out of GPU memory?)";
    release();
    return false;
  }

  // Scratch buffer for nppiMean (sized for the larger of the two reductions;
  // both images share the same ROI so one query suffices).
  size_t mean_bytes = 0;
  if (NppFailed(
          nppiMeanGetBufferHostSize_8u_C1R_Ctx(roi, &mean_bytes, ctx),
          "nppiMeanGetBufferHostSize_8u_C1R_Ctx", error)) {
    release();
    return false;
  }
  if (CudaFailed(cudaMalloc(&d_scratch, mean_bytes), "cudaMalloc(scratch)",
                 error) ||
      CudaFailed(cudaMalloc(&d_mean, sizeof(Npp64f)), "cudaMalloc(mean)",
                 error)) {
    release();
    return false;
  }

  // ---- Upload source (host is unpadded; device is pitched). -------------
  if (CudaFailed(
          cudaMemcpy2D(d_src, src_step, input.pixels.data(), width, width,
                       height, cudaMemcpyHostToDevice),
          "cudaMemcpy2D(upload)", error)) {
    release();
    return false;
  }

  cudaEventRecord(impl_->start, impl_->stream);

  // ---- 1. Gaussian denoising (NPP). -------------------------------------
  if (NppFailed(nppiFilterGaussBorder_8u_C1R_Ctx(
                    d_src, src_step, roi, offset, d_blur, blur_step, roi,
                    gauss_mask, NPP_BORDER_REPLICATE, ctx),
                "nppiFilterGaussBorder_8u_C1R_Ctx", error)) {
    release();
    return false;
  }

  // ---- 2. Sobel horizontal + vertical gradients (NPP, 8u -> 16s). -------
  if (NppFailed(nppiFilterSobelHorizBorder_8u16s_C1R_Ctx(
                    d_blur, blur_step, roi, offset, d_gx, gx_step, roi,
                    NPP_MASK_SIZE_3_X_3, NPP_BORDER_REPLICATE, ctx),
                "nppiFilterSobelHorizBorder_8u16s_C1R_Ctx", error) ||
      NppFailed(nppiFilterSobelVertBorder_8u16s_C1R_Ctx(
                    d_blur, blur_step, roi, offset, d_gy, gy_step, roi,
                    NPP_MASK_SIZE_3_X_3, NPP_BORDER_REPLICATE, ctx),
                "nppiFilterSobelVertBorder_8u16s_C1R_Ctx", error)) {
    release();
    return false;
  }

  // ---- 3. Gradient magnitude (custom kernel). ---------------------------
  const dim3 block(16, 16);
  const dim3 grid((width + block.x - 1) / block.x,
                  (height + block.y - 1) / block.y);
  SobelMagnitudeKernel<<<grid, block, 0, impl_->stream>>>(
      d_gx, gx_step, d_gy, gy_step, d_edge, edge_step, width, height);
  if (CudaFailed(cudaGetLastError(), "SobelMagnitudeKernel launch", error)) {
    release();
    return false;
  }

  // ---- 4. Mean statistics (NPP) for source and edge images. -------------
  double mean_input = 0.0, mean_edge = 0.0;
  if (NppFailed(nppiMean_8u_C1R_Ctx(d_src, src_step, roi, d_scratch, d_mean,
                                    ctx),
                "nppiMean_8u_C1R_Ctx(src)", error) ||
      CudaFailed(cudaMemcpyAsync(&mean_input, d_mean, sizeof(double),
                                 cudaMemcpyDeviceToHost, impl_->stream),
                 "cudaMemcpyAsync(mean_input)", error) ||
      NppFailed(nppiMean_8u_C1R_Ctx(d_edge, edge_step, roi, d_scratch, d_mean,
                                    ctx),
                "nppiMean_8u_C1R_Ctx(edge)", error) ||
      CudaFailed(cudaMemcpyAsync(&mean_edge, d_mean, sizeof(double),
                                 cudaMemcpyDeviceToHost, impl_->stream),
                 "cudaMemcpyAsync(mean_edge)", error)) {
    release();
    return false;
  }

  cudaEventRecord(impl_->stop, impl_->stream);

  // ---- Download requested result images. --------------------------------
  if (blurred != nullptr) {
    blurred->width = width;
    blurred->height = height;
    blurred->pixels.resize(static_cast<size_t>(width) * height);
    if (CudaFailed(cudaMemcpy2DAsync(blurred->pixels.data(), width, d_blur,
                                     blur_step, width, height,
                                     cudaMemcpyDeviceToHost, impl_->stream),
                   "cudaMemcpy2DAsync(blur)", error)) {
      release();
      return false;
    }
  }
  std::vector<Npp8u> edge_host(static_cast<size_t>(width) * height);
  if (CudaFailed(cudaMemcpy2DAsync(edge_host.data(), width, d_edge, edge_step,
                                   width, height, cudaMemcpyDeviceToHost,
                                   impl_->stream),
                 "cudaMemcpy2DAsync(edge)", error)) {
    release();
    return false;
  }

  if (CudaFailed(cudaStreamSynchronize(impl_->stream),
                 "cudaStreamSynchronize", error)) {
    release();
    return false;
  }

  // ---- Assemble outputs and statistics. ---------------------------------
  if (edges != nullptr) {
    edges->width = width;
    edges->height = height;
    edges->pixels = edge_host;
  }
  if (stats != nullptr) {
    size_t edge_pixels = 0;
    const auto threshold = static_cast<Npp8u>(params.edge_threshold);
    for (Npp8u v : edge_host) {
      if (v >= threshold) ++edge_pixels;
    }
    float gpu_ms = 0.0f;
    cudaEventElapsedTime(&gpu_ms, impl_->start, impl_->stop);
    stats->mean_input = mean_input;
    stats->mean_edge = mean_edge;
    stats->edge_pixel_pct =
        100.0 * static_cast<double>(edge_pixels) / edge_host.size();
    stats->gpu_ms = gpu_ms;
  }

  release();
  return true;
}

}  // namespace npp_batch
