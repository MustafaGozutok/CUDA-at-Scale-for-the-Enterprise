// Host-side reader/writer for binary (P5) grayscale PGM images.
//
// PGM is used because it is trivial to parse without any third-party image
// library, which keeps this project self-contained and easy to build inside
// the Coursera lab. The dataset preparation script converts the downloaded
// BSDS300 photographs into 8-bit grayscale P5 files that this module reads.

#ifndef NPP_IMAGE_BATCH_PGM_IMAGE_H_
#define NPP_IMAGE_BATCH_PGM_IMAGE_H_

#include <cstdint>
#include <string>
#include <vector>

namespace npp_batch {

// A single-channel, 8-bit grayscale image stored row-major with no padding.
struct GrayImage {
  int width = 0;
  int height = 0;
  std::vector<std::uint8_t> pixels;  // size == width * height

  bool empty() const { return width <= 0 || height <= 0 || pixels.empty(); }
};

// Reads a binary (P5) PGM file into `image`. Comments and arbitrary
// whitespace between header tokens are tolerated. On failure returns false
// and writes a human-readable reason into `error`.
bool ReadPgm(const std::string& path, GrayImage* image, std::string* error);

// Writes `image` as a binary (P5) PGM file. On failure returns false and
// writes a human-readable reason into `error`.
bool WritePgm(const std::string& path, const GrayImage& image,
              std::string* error);

}  // namespace npp_batch

#endif  // NPP_IMAGE_BATCH_PGM_IMAGE_H_
