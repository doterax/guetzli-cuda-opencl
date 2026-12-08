<p align="center"><img src="https://cloud.githubusercontent.com/assets/203457/24553916/1f3f88b6-162c-11e7-990a-731b2560f15c.png" alt="Guetzli" width="64"></p>

# Guetzli CUDA/OpenCL

[![CI](https://github.com/doterax/guetzli-cuda-opencl/actions/workflows/ci.yml/badge.svg)](https://github.com/doterax/guetzli-cuda-opencl/actions/workflows/ci.yml)

GPU-accelerated JPEG encoder based on [Google Guetzli](https://github.com/google/guetzli). Guetzli searches for the smallest standard JPEG that a perceptual model (butteraugli) rates as close enough to the original. Its output is byte-identical to Google's Guetzli; this fork only makes it faster. How it stacks up against libjpeg-turbo, MozJPEG and jpegli today: [How does it compare?](#how-does-it-compare)

This fork adds **CUDA** and **OpenCL** support to dramatically speed up encoding:

| Method | Example (750×400) |
|--------|-------------------|
| Original CPU | 14.7 s |
| Procedure Optimised (`--c`) | 8.2 s |
| OpenCL (`--opencl`) | 1.5 s |
| CUDA (`--cuda`) | 0.8 s |

The binary auto-detects the best available backend at runtime. On systems
without an NVIDIA GPU, CUDA is simply skipped — no driver required to start
the program.

## How does it compare?

We measured Guetzli against libjpeg-turbo 3.0.4, MozJPEG 4.1.5 and jpegli
(libjxl 0.11.1) on 63 images: photos, screenshots, text, line art, grainy
photos, game art and aerial photos. Each encoder's quality setting was swept,
and the results were compared at equal quality using three metrics. Full
method, charts, per-image numbers and raw data:
**[docs/benchmarks.md](docs/benchmarks.md)**. It can be reproduced with
[`tools/benchmark`](tools/benchmark/README.md).

File size relative to libjpeg-turbo at the same quality (negative = smaller,
geometric mean over the images every encoder can reach at that quality):

| Quality measured with | Images | MozJPEG | jpegli | Guetzli |
|---|---:|---:|---:|---:|
| ssimulacra2 = 85 (high quality) | 58 | +7% | **−14%** | +9% |
| ssimulacra2 = 90 (near visually lossless) | 46 | +16% | **−15%** | +16% |
| Guetzli's own butteraugli = 1.5 | 62 | +19% | **−23%** | −5% |

| Encoder | Encode time per megapixel |
|---|---:|
| libjpeg-turbo | 40 ms |
| jpegli | 57 ms |
| MozJPEG | 250 ms |
| Guetzli, this fork, CUDA (RTX 3060 Laptop) | 2.7 s |
| Guetzli, CPU | 27 s |

### Why Guetzli when jpegli exists?

For file size, it isn't worth it: **if you want the smallest standard JPEG,
use jpegli.** It beat Guetzli on 57 of 58 images at equal quality, even when
scored with the butteraugli version Guetzli itself optimizes, and it is about
45× faster than Guetzli on a GPU. Guetzli's advantage over libjpeg only shows up
on its own metric (about 5-10% on photos with a modern libjpeg-turbo, less than
the 20-30% from 2017). On ssimulacra2 it produces larger files than libjpeg-turbo.

This fork is still useful when:
- an existing pipeline is built around Guetzli's output and must stay
  byte-identical, but faster: 10× faster on a laptop GPU than on the CPU;
- you research perceptual encoding: Guetzli is the clearest open
  implementation of "search the encoding against a perceptual model", and
  the GPU backends make experiments affordable.

## Quick Start

```bash
# Build dependencies (one-time)
cmake -S external -B external/build -DCMAKE_BUILD_TYPE=Release
cmake --build external/build

# Build and test (Windows/MinGW: add -DCMAKE_C_COMPILER=gcc -DCMAKE_CXX_COMPILER=g++)
cmake --preset release
cmake --build --preset release
ctest --preset release

# Run (build/release/bin/guetzli)
guetzli [--quality Q] [--verbose] input.png output.jpg
```

See [BUILD.md](BUILD.md) for full build instructions, prerequisites, and
CI/CD documentation.

## Usage

```bash
guetzli [--quality Q] [--verbose] original.png output.jpg
guetzli [--quality Q] [--verbose] original.jpg output.jpg   # requires FULL_JPEG
guetzli [--quality Q] [--verbose] original.tiff output.jpg
```

You can also force a specific backend:

```bash
guetzli --cuda   input.png output.jpg   # Force CUDA
guetzli --opencl input.png output.jpg   # Force OpenCL
guetzli --c      input.png output.jpg   # CPU with procedure optimisation
guetzli --auto   input.png output.jpg   # Auto-detect best backend (default)
```

**Notes:**
- Guetzli uses ~300 MB of memory per 1 MPix of input.
- Guetzli assumes sRGB input with a gamma of 2.2.
- Prefer uncompressed (PNG/TIFF) input for best results.
- JPEG alpha channels are not supported; PNG alpha is composited on black.

## Supported Platforms

| Platform | CUDA | OpenCL | Tested |
|----------|------|--------|--------|
| Windows x64 (MinGW-w64 UCRT / MSYS2) | ✅ | ✅ | CI |
| Linux x64 (GCC) | ✅ | ✅ | CI |
| macOS arm64 (Apple Silicon) | — | ✅ | CI |

### CUDA requirements

An NVIDIA driver with CUDA 11.8 support (R520 or newer) and a Maxwell or newer GPU. Pascal, Turing,
Ampere and Ada GPUs (GTX 10xx, RTX 20xx/30xx/40xx and their workstation versions) run native code
embedded in the binary. Other GPUs, including newer ones, compile the embedded PTX on the first run
(several seconds; the driver caches the result). If CUDA cannot be used, the message names the
reason and guetzli falls back to OpenCL or the CPU.

### Windows runtime

The Windows binary is self-contained except for the **Universal C Runtime (UCRT)**, which it links
dynamically. The UCRT is part of Windows 10 and 11 (and Windows Server 2016 and later), so nothing needs to
be installed there. On Windows 7 SP1, 8.1 and Server 2012 (R2) install the
[Update for Universal C Runtime in Windows (KB2999226)](https://support.microsoft.com/en-us/topic/update-for-universal-c-runtime-in-windows-c0514201-7fe6-95a3-b0a5-287930f3560c)
or let Windows Update install it. Background: [Universal CRT deployment](https://learn.microsoft.com/en-us/cpp/windows/universal-crt-deployment).

## Building

| Step | Command |
|------|---------|
| Build external deps | `cmake -S external -B external/build -DCMAKE_BUILD_TYPE=Release && cmake --build external/build` |
| Release build | `cmake --preset release && cmake --build --preset release` |
| Debug build | `cmake --preset debug && cmake --build --preset debug` |
| OpenCL-only | `cmake --preset release -DGUETZLI_WITH_CUDA=OFF` |
| Run tests | `ctest --preset release` |

Full details (prerequisites, GitHub Actions setup, troubleshooting) are in
[BUILD.md](BUILD.md).

## GitHub Actions CI/CD

Every pull request is built and tested on Linux, Windows (MSYS2 UCRT64), and macOS.
Pushing a `v*` tag (e.g. `v1.3.0`) creates a GitHub Release with pre-built
binaries for all platforms.

See [BUILD.md § GitHub Actions CI/CD](BUILD.md#github-actions-cicd) for setup
instructions.

## Project Structure

```
app/              Command line and composition root
config/, logging/ Configuration value types, logger
core/             Encoder pipeline (encoder/), JPEG data and codec (jpeg/), output image and
                  DCT (image/), butteraugli and scoring (quality/), image I/O (io/)
backend/          CPU, OpenCL, CUDA and check-mode backends (GPU host code)
kernels/          The GPU kernel source (OpenCL C, also compiled to PTX) and its embedded headers
third_party/      Bundled: minilzo, OpenCL headers, CLI11, doctest
external/         CMake superbuild for zlib, libpng, libtiff, libjpeg-turbo,
                  OpenCL ICD loader
tests/            Smoke-test suite + sample images
tools/benchmark/  Encoder comparison (corpus, sweep, report) behind docs/benchmarks.md
.github/          CI/CD workflow
```

## Contributing

1. Fork and create a feature branch.
2. Ensure `ctest --preset release` passes on at least one platform.
3. Open a pull request — CI will build on all three platforms.
4. See [CONTRIBUTING.md](CONTRIBUTING.md) for details.

## License

Apache 2.0 — see [LICENSE](LICENSE).

## Acknowledgements

- [Google Guetzli](https://github.com/google/guetzli) — original JPEG
  encoder.
- Original CUDA/OpenCL acceleration by strongtu, ianhuang, chriskzhou,
  stephendeng @ Tencent.
