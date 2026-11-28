# Encoder benchmark

Reproduces the numbers in [`docs/benchmarks.md`](../../docs/benchmarks.md):
Guetzli against libjpeg-turbo, MozJPEG and jpegli, scored with ssimulacra2 and
two generations of butteraugli on photos, screenshots, line art and grainy photos.

Nothing here is part of the guetzli build. Everything it downloads or builds
lands in `build/`, `install/`, `corpus/` and `work/` here, all ignored by git.

## 1. Tools

Build the main dependency superbuild first (`external/`, for libjpeg-turbo's
`cjpeg`/`djpeg`), plus guetzli itself (`build/release/bin/guetzli`). Then:

```bash
cmake -S tools/benchmark -B tools/benchmark/build -G Ninja \
      -DCMAKE_C_COMPILER=gcc -DCMAKE_CXX_COMPILER=g++
cmake --build tools/benchmark/build
```

This builds pinned releases of libjxl (`cjpegli`, `ssimulacra2`,
`butteraugli_main`), MozJPEG (installed as `mozjpeg-cjpeg`) and Guetzli's own
2017 butteraugli from a pinned google/guetzli commit (`butteraugli_guetzli`)
into `tools/benchmark/install/bin`. On Windows libjxl is built with Visual Studio
2022 (MSVC): the MinGW-GCC build of ssimulacra2 crashed at random in AVX2 code
(GCC can't align 32-byte stack values on Win64).

## 2. Corpus

```bash
python -I tools/benchmark/fetch_corpus.py
```

Downloads the Kodak suite and a few Wikimedia Commons PNGs (sha256-checked
against `corpus.json`), renders the synthetic images (text, code, UI, chart,
logo, film grain) with ImageMagick 7, and normalizes everything to 8-bit sRGB.
Wikimedia rate-limits bursts; the script backs off and retries.

## 3. Run

```bash
python -I tools/benchmark/bench.py           # quality sweep -> work/results.csv (resumable)
python -I tools/benchmark/bench.py --speed --only kodim01 kodim08 kodim13 kodim23 gnome_files
                                             # timing pass -> work/speed.csv
python -I tools/benchmark/report.py          # tables in docs/benchmarks.md + charts/CSV in docs/benchmarks/
```

The sweep runs CPU encoders in parallel and one Guetzli at a time on the GPU
(`--guetzli-backend cuda|opencl|c`; all three produce byte-identical files, see
`tests/regress`). About an hour on a laptop RTX 3060. Run the timing pass on an
idle machine: it runs every encoder alone and keeps the best of three runs.

## Method in one paragraph

Each encoder sweeps its own quality knob with its default options. Every JPEG is
decoded by libjpeg-turbo's `djpeg` and scored against the source. Per image,
`report.py` interpolates the size each encoder needs to reach a target score,
then compares sizes only on images where all four encoders reach that target
(Guetzli can't go below quality 84). Results are geometric means of per-image
size ratios to libjpeg-turbo.
