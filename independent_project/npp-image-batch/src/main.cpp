// Command-line driver for the NPP grayscale image-batch pipeline.
//
// It scans an input directory for binary PGM images, runs every one of them
// through the GPU pipeline in a single execution, writes the denoised and
// edge-map results to an output directory, and records per-image metrics to
// a CSV file. This is the "at scale" entry point: one invocation processes
// hundreds of images.
//
// Example:
//   image_batch --input data/input --output data/output \
//               --csv results/results.csv --mask 5 --threshold 64

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include "image_pipeline.h"
#include "pgm_image.h"

namespace fs = std::filesystem;

namespace {

struct Options {
  std::string input_dir = "data/input";
  std::string output_dir = "data/output";
  std::string csv_path = "results/results.csv";
  int gauss_mask = 5;
  int edge_threshold = 64;
  int limit = 0;          // 0 == no limit
  bool write_images = true;
};

void PrintUsage(const char* program) {
  std::cout
      << "Usage: " << program << " [options]\n\n"
      << "GPU batch image processor (Gaussian denoise + Sobel edge map)\n"
      << "built on the CUDA NPP library plus a custom magnitude kernel.\n\n"
      << "Options:\n"
      << "  --input <dir>       Directory of input .pgm images "
         "(default: data/input)\n"
      << "  --output <dir>      Directory for output images "
         "(default: data/output)\n"
      << "  --csv <file>        Per-image metrics CSV "
         "(default: results/results.csv)\n"
      << "  --mask <3|5|7|9|11> Gaussian window size (default: 5)\n"
      << "  --threshold <0-255> Edge-magnitude threshold for the\n"
      << "                      edge-pixel percentage (default: 64)\n"
      << "  --limit <N>         Process at most N images (default: all)\n"
      << "  --no-images         Compute metrics only; skip writing outputs\n"
      << "  --help              Show this message and exit\n";
}

// Minimal, dependency-free flag parser. Returns false if the user asked for
// help or passed something invalid.
bool ParseArgs(int argc, char** argv, Options* opts, bool* show_help) {
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    auto next = [&](const char* name) -> std::string {
      if (i + 1 >= argc) {
        std::cerr << "error: " << name << " requires a value\n";
        return std::string();
      }
      return argv[++i];
    };
    if (arg == "--help" || arg == "-h") {
      *show_help = true;
      return true;
    } else if (arg == "--input") {
      opts->input_dir = next("--input");
    } else if (arg == "--output") {
      opts->output_dir = next("--output");
    } else if (arg == "--csv") {
      opts->csv_path = next("--csv");
    } else if (arg == "--mask") {
      opts->gauss_mask = std::atoi(next("--mask").c_str());
    } else if (arg == "--threshold") {
      opts->edge_threshold = std::atoi(next("--threshold").c_str());
    } else if (arg == "--limit") {
      opts->limit = std::atoi(next("--limit").c_str());
    } else if (arg == "--no-images") {
      opts->write_images = false;
    } else {
      std::cerr << "error: unknown argument '" << arg << "'\n";
      return false;
    }
  }
  return true;
}

// Collects and sorts every *.pgm file directly inside `dir`.
std::vector<fs::path> ListPgmFiles(const fs::path& dir) {
  std::vector<fs::path> files;
  if (!fs::is_directory(dir)) return files;
  for (const auto& entry : fs::directory_iterator(dir)) {
    if (!entry.is_regular_file()) continue;
    std::string ext = entry.path().extension().string();
    std::transform(ext.begin(), ext.end(), ext.begin(),
                   [](unsigned char c) { return std::tolower(c); });
    if (ext == ".pgm") files.push_back(entry.path());
  }
  std::sort(files.begin(), files.end());
  return files;
}

}  // namespace

int main(int argc, char** argv) {
  Options opts;
  bool show_help = false;
  if (!ParseArgs(argc, argv, &opts, &show_help)) {
    PrintUsage(argv[0]);
    return EXIT_FAILURE;
  }
  if (show_help) {
    PrintUsage(argv[0]);
    return EXIT_SUCCESS;
  }

  std::vector<fs::path> files = ListPgmFiles(opts.input_dir);
  if (files.empty()) {
    std::cerr << "error: no .pgm files found in '" << opts.input_dir
              << "'. Run scripts/prepare_dataset.py first.\n";
    return EXIT_FAILURE;
  }
  if (opts.limit > 0 && static_cast<int>(files.size()) > opts.limit) {
    files.resize(opts.limit);
  }

  std::error_code ec;
  fs::create_directories(opts.output_dir, ec);
  const fs::path csv_path(opts.csv_path);
  if (csv_path.has_parent_path()) {
    fs::create_directories(csv_path.parent_path(), ec);
  }

  npp_batch::GpuImageProcessor processor;
  std::cout << "GPU: " << processor.device_description() << "\n";
  std::cout << "Found " << files.size() << " image(s) in '" << opts.input_dir
            << "'\n";
  std::cout << "Gaussian mask: " << opts.gauss_mask
            << "  edge threshold: " << opts.edge_threshold << "\n\n";

  std::ofstream csv(csv_path);
  if (!csv) {
    std::cerr << "error: cannot write CSV to '" << opts.csv_path << "'\n";
    return EXIT_FAILURE;
  }
  csv << "filename,width,height,mean_input,mean_edge,edge_pixel_pct,gpu_ms\n";

  npp_batch::PipelineParams params;
  params.gauss_mask = opts.gauss_mask;
  params.edge_threshold = opts.edge_threshold;

  std::size_t ok = 0, failed = 0;
  std::uint64_t total_pixels = 0;
  double total_gpu_ms = 0.0;
  const auto wall_start = std::chrono::steady_clock::now();

  for (std::size_t i = 0; i < files.size(); ++i) {
    const fs::path& path = files[i];
    std::string error;

    npp_batch::GrayImage input;
    if (!npp_batch::ReadPgm(path.string(), &input, &error)) {
      std::cerr << "[skip] " << path.filename().string() << ": " << error
                << "\n";
      ++failed;
      continue;
    }

    npp_batch::GrayImage blurred, edges;
    npp_batch::ImageStats stats;
    npp_batch::GrayImage* blur_out = opts.write_images ? &blurred : nullptr;
    npp_batch::GrayImage* edge_out = opts.write_images ? &edges : nullptr;
    if (!processor.Process(input, params, blur_out, edge_out, &stats,
                           &error)) {
      std::cerr << "[fail] " << path.filename().string() << ": " << error
                << "\n";
      ++failed;
      continue;
    }

    if (opts.write_images) {
      const std::string stem = path.stem().string();
      const fs::path blur_path =
          fs::path(opts.output_dir) / (stem + "_blur.pgm");
      const fs::path edge_path =
          fs::path(opts.output_dir) / (stem + "_edge.pgm");
      if (!npp_batch::WritePgm(blur_path.string(), blurred, &error) ||
          !npp_batch::WritePgm(edge_path.string(), edges, &error)) {
        std::cerr << "[warn] " << path.filename().string()
                  << ": output write failed: " << error << "\n";
      }
    }

    csv << path.filename().string() << ',' << input.width << ','
        << input.height << ',' << stats.mean_input << ',' << stats.mean_edge
        << ',' << stats.edge_pixel_pct << ',' << stats.gpu_ms << '\n';

    total_pixels += static_cast<std::uint64_t>(input.width) * input.height;
    total_gpu_ms += stats.gpu_ms;
    ++ok;

    if ((i + 1) % 25 == 0 || i + 1 == files.size()) {
      std::cout << "  processed " << (i + 1) << '/' << files.size() << "\r"
                << std::flush;
    }
  }

  const auto wall_end = std::chrono::steady_clock::now();
  const double wall_ms =
      std::chrono::duration<double, std::milli>(wall_end - wall_start)
          .count();

  csv.close();
  const double megapixels = static_cast<double>(total_pixels) / 1.0e6;
  std::cout << "\n\n==== Summary ====\n";
  std::cout << "Images processed : " << ok << " (" << failed
            << " failed)\n";
  std::cout << "Total pixels     : " << total_pixels << " ("
            << megapixels << " MP)\n";
  std::cout << "GPU compute time : " << total_gpu_ms << " ms\n";
  std::cout << "Wall-clock time  : " << wall_ms << " ms\n";
  if (total_gpu_ms > 0.0) {
    std::cout << "GPU throughput   : " << (megapixels / (total_gpu_ms / 1.0e3))
              << " MP/s\n";
  }
  std::cout << "Metrics CSV      : " << opts.csv_path << "\n";
  if (opts.write_images) {
    std::cout << "Output images    : " << opts.output_dir << "\n";
  }
  return failed > 0 && ok == 0 ? EXIT_FAILURE : EXIT_SUCCESS;
}
