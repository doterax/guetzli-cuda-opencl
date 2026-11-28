#!/usr/bin/env python3
"""Encode the corpus with each encoder over a quality sweep and score the results.

For every (image, encoder, setting) it records the JPEG size and two metrics:
  ssimulacra2          (higher = better; ~90 visually lossless, ~70 high quality)
  butteraugli max/3-norm (libjxl's current butteraugli; lower = better)
  butteraugli_guetzli  (Guetzli's own 2017 butteraugli, the metric it optimizes
                        and the one behind Google's "20-30% smaller" claim)
All JPEGs are decoded by the same decoder (libjpeg-turbo djpeg) before scoring.

Results go to results.csv (appended; rows already present are skipped, so an
interrupted run resumes). `--speed` instead measures encode time sequentially
(no other load, best of N) and writes speed.csv.

Encoders use their own recommended defaults (chroma subsampling, progressive
mode, etc.); only the quality knob is swept:
  libjpeg-turbo  cjpeg -optimize -quality Q   (+ a -sample 1x1 sweep)
  mozjpeg        cjpeg -quality Q            (trellis, progressive; + a -sample 1x1 sweep)
  jpegli         cjpegli -d DISTANCE          (plain YCbCr JPEG, no XYB)
  guetzli        guetzli --quality Q          (Q >= 84 is a hard floor)
"""
import argparse
import concurrent.futures as cf
import csv
import json
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
EXE = ".exe" if os.name == "nt" else ""

SWEEPS = {
    "libjpeg-turbo": [40, 50, 60, 70, 75, 80, 84, 87, 90, 92, 94, 96, 98],
    "mozjpeg":       [40, 50, 60, 70, 75, 80, 84, 87, 90, 92, 94, 96, 98],
    # Same encoders with 4:4:4 chroma (-sample 1x1). Their 4:2:0 default caps the
    # reachable quality on text and coloured edges; report.py merges each pair
    # into one curve (best of both per image), so subsampling counts as part of
    # the quality knob instead of handicapping them.
    "libjpeg-turbo-444": [70, 80, 84, 87, 90, 92, 94, 96, 98],
    "mozjpeg-444":       [70, 80, 84, 87, 90, 92, 94, 96, 98],
    "jpegli":        [4.0, 3.0, 2.5, 2.0, 1.7, 1.4, 1.2, 1.0, 0.85, 0.7, 0.6, 0.5, 0.4],
    "guetzli":       [84, 85, 86, 88, 90, 92, 94, 96, 98, 100],
}
SPEED_SETTINGS = {"libjpeg-turbo": 90, "mozjpeg": 90, "jpegli": 1.0, "guetzli": 90}

FIELDS = ["image", "category", "width", "height", "encoder", "setting", "bytes", "bpp",
          "encode_s", "ssimulacra2", "butteraugli_max", "butteraugli_p3", "butteraugli_guetzli"]


class Tools:
    def __init__(self, args):
        bench_bin = args.tools_dir
        ext_bin = args.external_dir
        self.cjpeg = ext_bin / f"cjpeg{EXE}"
        self.djpeg = ext_bin / f"djpeg{EXE}"
        self.mozjpeg = bench_bin / f"mozjpeg-cjpeg{EXE}"
        self.cjpegli = bench_bin / f"cjpegli{EXE}"
        self.ssimulacra2 = bench_bin / f"ssimulacra2{EXE}"
        self.butteraugli = bench_bin / f"butteraugli_main{EXE}"
        self.butteraugli_guetzli = bench_bin / f"butteraugli_guetzli{EXE}"
        self.guetzli = args.guetzli
        self.guetzli_backend = args.guetzli_backend
        for p in vars(self).values():
            if isinstance(p, Path) and not p.exists():
                sys.exit(f"missing tool: {p} (see tools/benchmark/README.md)")

    def encode_cmd(self, encoder, setting, ppm, png, out):
        if encoder == "libjpeg-turbo":
            return [self.cjpeg, "-optimize", "-quality", str(setting), "-outfile", out, ppm]
        if encoder == "mozjpeg":
            return [self.mozjpeg, "-quality", str(setting), "-outfile", out, ppm]
        if encoder == "libjpeg-turbo-444":
            return [self.cjpeg, "-optimize", "-sample", "1x1", "-quality", str(setting), "-outfile", out, ppm]
        if encoder == "mozjpeg-444":
            return [self.mozjpeg, "-sample", "1x1", "-quality", str(setting), "-outfile", out, ppm]
        if encoder == "jpegli":
            return [self.cjpegli, ppm, out, "-d", str(setting)]
        if encoder == "guetzli":
            return [self.guetzli, f"--{self.guetzli_backend}", "--quality", str(setting), png, out]
        raise ValueError(encoder)


def run(cmd):
    return subprocess.run([str(c) for c in cmd], check=True, capture_output=True, text=True).stdout


def timed(cmd):
    t0 = time.perf_counter()
    run(cmd)
    return time.perf_counter() - t0


def score(tools, ref_ppm, ref_png, jpg, workdir):
    dec = workdir / (jpg.stem + ".dec.ppm")
    run([tools.djpeg, "-outfile", dec, jpg])
    try:
        ssim = float(run([tools.ssimulacra2, ref_ppm, dec]).strip().splitlines()[-1])
        out = run([tools.butteraugli, ref_ppm, dec, "--pnorm", "3"])
        bmax = float(out.strip().splitlines()[0])
        p3 = float(re.search(r"3-norm:\s*([0-9.]+)", out).group(1))
        # Reads PNG / JPEG itself (libjpeg-turbo decoder, same as djpeg).
        bg = float(run([tools.butteraugli_guetzli, ref_png, jpg]).strip().splitlines()[-1])
    finally:
        dec.unlink(missing_ok=True)
    return ssim, bmax, p3, bg


def fmt_setting(setting):
    return f"{setting:g}"


def load_done(path):
    if not path.exists():
        return set()
    with open(path, newline="") as f:
        return {(r["image"], r["encoder"], r["setting"]) for r in csv.DictReader(f)}


def bench(args, tools, images):
    done = load_done(args.results)
    tasks = [(img, enc, s) for img in images for enc in args.encoders for s in SWEEPS[enc]
             if (img["name"], enc, fmt_setting(s)) not in done]
    print(f"{len(tasks)} encodes to run ({len(done)} already in {args.results})", file=sys.stderr)
    if not tasks:
        return

    new_file = not args.results.exists()
    lock = threading.Lock()
    gpu = threading.Semaphore(1)  # one guetzli at a time: it owns the GPU
    workdir = Path(tempfile.mkdtemp(prefix="bench-", dir=args.work))
    progress = {"n": 0}

    with open(args.results, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        if new_file:
            writer.writeheader()

        def job(task):
            img, enc, s = task
            ppm = args.corpus / f"{img['name']}.ppm"
            png = args.corpus / f"{img['name']}.png"
            jpg = workdir / f"{img['name']}.{enc}.{fmt_setting(s)}.jpg"
            cmd = tools.encode_cmd(enc, s, ppm, png, jpg)
            if enc == "guetzli":
                with gpu:
                    secs = timed(cmd)
            else:
                secs = timed(cmd)
            size = jpg.stat().st_size
            ssim, bmax, p3, bg = score(tools, ppm, png, jpg, workdir)
            if args.keep:
                jpg.replace(args.work / jpg.name)
            else:
                jpg.unlink()
            pixels = img["width"] * img["height"]
            row = {"image": img["name"], "category": img["category"], "width": img["width"],
                   "height": img["height"], "encoder": enc, "setting": fmt_setting(s),
                   "bytes": size, "bpp": f"{size * 8 / pixels:.5f}", "encode_s": f"{secs:.3f}",
                   "ssimulacra2": f"{ssim:.4f}", "butteraugli_max": f"{bmax:.4f}",
                   "butteraugli_p3": f"{p3:.4f}", "butteraugli_guetzli": f"{bg:.4f}"}
            with lock:
                writer.writerow(row)
                f.flush()
                progress["n"] += 1
                print(f"[{progress['n']}/{len(tasks)}] {img['name']} {enc} {fmt_setting(s)}: "
                      f"{row['bpp']} bpp, ssimulacra2 {ssim:.2f}, BA p3 {p3:.3f}", file=sys.stderr)

        # Guetzli tasks first so the GPU is busy while the CPU pool works the rest.
        tasks.sort(key=lambda t: t[1] != "guetzli")
        with cf.ThreadPoolExecutor(max_workers=args.jobs) as pool:
            for fut in cf.as_completed([pool.submit(job, t) for t in tasks]):
                fut.result()
    os.rmdir(workdir)


def speed(args, tools, images):
    """Sequential encode timing, best of --reps, nothing else running."""
    variants = [(enc, None) for enc in args.encoders if enc in SPEED_SETTINGS and enc != "guetzli"]
    if "guetzli" in args.encoders:
        variants += [("guetzli", b) for b in args.speed_backends]
    workdir = Path(tempfile.mkdtemp(prefix="speed-", dir=args.work))
    rows = []
    for img in images:
        ppm = args.corpus / f"{img['name']}.ppm"
        png = args.corpus / f"{img['name']}.png"
        mp = img["width"] * img["height"] / 1e6
        for enc, backend in variants:
            s = SPEED_SETTINGS[enc]
            jpg = workdir / "out.jpg"
            if backend:
                tools.guetzli_backend = backend
            cmd = tools.encode_cmd(enc, s, ppm, png, jpg)
            reps = 1 if backend == "c" else args.reps
            best = min(timed(cmd) for _ in range(reps))
            label = f"guetzli ({backend})" if backend else enc
            rows.append({"image": img["name"], "megapixels": f"{mp:.4f}", "encoder": label,
                         "setting": fmt_setting(s), "seconds": f"{best:.4f}",
                         "ms_per_mp": f"{best * 1000 / mp:.1f}"})
            print(f"{img['name']} {label}: {best:.3f}s ({best / mp:.3f} s/MP)", file=sys.stderr)
    jpg.unlink(missing_ok=True)
    os.rmdir(workdir)
    with open(args.speed_out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--corpus", type=Path, default=HERE / "corpus")
    ap.add_argument("--work", type=Path, default=HERE / "work")
    ap.add_argument("--results", type=Path, default=HERE / "work" / "results.csv")
    ap.add_argument("--speed-out", type=Path, default=HERE / "work" / "speed.csv")
    ap.add_argument("--tools-dir", type=Path, default=HERE / "install" / "bin")
    ap.add_argument("--external-dir", type=Path, default=REPO / "external" / "install" / "bin")
    ap.add_argument("--guetzli", type=Path, default=REPO / "build" / "release" / "bin" / f"guetzli{EXE}")
    ap.add_argument("--guetzli-backend", default="cuda", choices=["c", "opencl", "cuda"],
                    help="backend for the sweep (all backends produce identical output)")
    ap.add_argument("--encoders", nargs="+", default=list(SWEEPS), choices=list(SWEEPS))
    ap.add_argument("--only", nargs="+", help="image names")
    ap.add_argument("--categories", nargs="+", help="restrict to these categories")
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--keep", action="store_true", help="keep the encoded JPEGs in --work")
    ap.add_argument("--speed", action="store_true", help="run the timing pass instead of the sweep")
    ap.add_argument("--speed-backends", nargs="+", default=["cuda", "c"])
    ap.add_argument("--reps", type=int, default=3)
    args = ap.parse_args()

    args.work.mkdir(parents=True, exist_ok=True)
    tools = Tools(args)
    images = json.loads((args.corpus / "manifest.json").read_text(encoding="utf-8"))
    if args.only:
        images = [i for i in images if i["name"] in set(args.only)]
    if args.categories:
        images = [i for i in images if i["category"] in set(args.categories)]
    if not images:
        sys.exit("no images selected")
    (speed if args.speed else bench)(args, tools, images)


if __name__ == "__main__":
    main()
