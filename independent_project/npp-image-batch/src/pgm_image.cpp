#include "pgm_image.h"

#include <cctype>
#include <cstdio>
#include <fstream>
#include <sstream>

namespace npp_batch {
namespace {

// Reads the next whitespace-delimited header token from `stream`, skipping
// any '#' comment lines as required by the PGM specification.
bool ReadHeaderToken(std::istream* stream, std::string* token) {
  *token = "";
  char c;
  while (stream->get(c)) {
    if (std::isspace(static_cast<unsigned char>(c))) continue;
    if (c == '#') {  // Comment runs to end of line.
      while (stream->get(c) && c != '\n') {
      }
      continue;
    }
    do {
      token->push_back(c);
    } while (stream->get(c) &&
             !std::isspace(static_cast<unsigned char>(c)));
    return !token->empty();
  }
  return false;
}

}  // namespace

bool ReadPgm(const std::string& path, GrayImage* image, std::string* error) {
  std::ifstream in(path, std::ios::binary);
  if (!in) {
    *error = "cannot open file: " + path;
    return false;
  }

  std::string magic;
  if (!ReadHeaderToken(&in, &magic) || magic != "P5") {
    *error = "not a binary (P5) PGM file: " + path;
    return false;
  }

  std::string width_token, height_token, maxval_token;
  if (!ReadHeaderToken(&in, &width_token) ||
      !ReadHeaderToken(&in, &height_token) ||
      !ReadHeaderToken(&in, &maxval_token)) {
    *error = "truncated PGM header: " + path;
    return false;
  }

  int width = std::stoi(width_token);
  int height = std::stoi(height_token);
  int maxval = std::stoi(maxval_token);
  if (width <= 0 || height <= 0) {
    *error = "invalid image dimensions in: " + path;
    return false;
  }
  if (maxval <= 0 || maxval > 255) {
    *error = "only 8-bit PGM (maxval <= 255) is supported: " + path;
    return false;
  }

  // Exactly one whitespace byte separates the header from the pixel payload;
  // ReadHeaderToken already consumed it while terminating maxval_token.
  const std::size_t count = static_cast<std::size_t>(width) * height;
  image->width = width;
  image->height = height;
  image->pixels.resize(count);
  in.read(reinterpret_cast<char*>(image->pixels.data()),
          static_cast<std::streamsize>(count));
  if (static_cast<std::size_t>(in.gcount()) != count) {
    *error = "unexpected end of pixel data in: " + path;
    return false;
  }
  return true;
}

bool WritePgm(const std::string& path, const GrayImage& image,
              std::string* error) {
  if (image.empty()) {
    *error = "refusing to write an empty image to: " + path;
    return false;
  }
  std::ofstream out(path, std::ios::binary);
  if (!out) {
    *error = "cannot create file: " + path;
    return false;
  }
  out << "P5\n" << image.width << ' ' << image.height << "\n255\n";
  out.write(reinterpret_cast<const char*>(image.pixels.data()),
            static_cast<std::streamsize>(image.pixels.size()));
  if (!out) {
    *error = "failed while writing pixel data to: " + path;
    return false;
  }
  return true;
}

}  // namespace npp_batch
