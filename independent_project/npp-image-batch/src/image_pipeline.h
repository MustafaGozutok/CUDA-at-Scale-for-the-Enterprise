// GPU image-processing pipeline built on the CUDA NPP library.
//
// For each grayscale image the pipeline performs, entirely on the GPU:
//   1. Gaussian denoising         (NPP: nppiFilterGaussBorder)
//   2. Horizontal + vertical Sobel (NPP: nppiFilterSobelHoriz/VertBorder)
//   3. Gradient-magnitude edge map (custom CUDA kernel)
//   4. Mean-intensity statistics   (NPP: nppiMean)
//
// A single NppStreamContext and CUDA stream are created once and reused for
// every image in the batch, which is the recommended pattern for processing
// data "at scale". The public interface deliberately exposes no CUDA or NPP
// types so that callers (e.g. the CLI driver) need not depend on the toolkit
// headers.

#ifndef NPP_IMAGE_BATCH_IMAGE_PIPELINE_H_
#define NPP_IMAGE_BATCH_IMAGE_PIPELINE_H_

#include <memory>
#include <string>

#include "pgm_image.h"

namespace npp_batch {

// Tunable parameters for a single pipeline invocation.
struct PipelineParams {
  // Gaussian blur window. Must be one of {3, 5, 7, 9, 11}; mapped to the
  // corresponding NppiMaskSize.
  int gauss_mask = 5;
  // Pixels with edge magnitude >= edge_threshold are counted as "edge"
  // pixels when computing edge_pixel_pct. Range [0, 255].
  int edge_threshold = 64;
};

// Quantitative results produced for each processed image.
struct ImageStats {
  double mean_input = 0.0;     // NPP mean of the source image.
  double mean_edge = 0.0;      // NPP mean of the edge-magnitude image.
  double edge_pixel_pct = 0.0; // Percent of pixels above edge_threshold.
  float gpu_ms = 0.0f;         // GPU time for this image (CUDA events).
};

// Owns the reusable GPU/NPP context. Construct once, then call Process()
// repeatedly. Not copyable.
class GpuImageProcessor {
 public:
  // Initializes CUDA, selects the device and builds the NPP stream context.
  // Throws std::runtime_error if no usable CUDA device is available.
  GpuImageProcessor();
  ~GpuImageProcessor();

  GpuImageProcessor(const GpuImageProcessor&) = delete;
  GpuImageProcessor& operator=(const GpuImageProcessor&) = delete;

  // Human-readable description of the selected GPU (name + compute version).
  const std::string& device_description() const;

  // Runs the full pipeline on `input`. The denoised image is written to
  // `blurred`, the edge-magnitude image to `edges`, and metrics to `stats`.
  // Any of the output pointers may be null if that result is not needed.
  // Returns false and fills `error` on failure.
  bool Process(const GrayImage& input, const PipelineParams& params,
               GrayImage* blurred, GrayImage* edges, ImageStats* stats,
               std::string* error);

 private:
  class Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace npp_batch

#endif  // NPP_IMAGE_BATCH_IMAGE_PIPELINE_H_
