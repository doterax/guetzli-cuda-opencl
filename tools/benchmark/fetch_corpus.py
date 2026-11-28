#!/usr/bin/env python3
"""Download / generate the benchmark corpus described in corpus.json.

Output (default tools/benchmark/corpus/):
  originals/<name>.png   as downloaded or rendered
  <name>.ppm             normalized 8-bit sRGB RGB (input for cjpeg, mozjpeg,
                         cjpegli and the metrics)
  <name>.png             the same pixels as PNG (input for guetzli)
  manifest.json          name, category, size, sha256 of original and normalized

Downloaded files are checked against the sha256 in corpus.json when present;
--pin writes the observed hashes back into corpus.json.

Needs ImageMagick 7 (`magick`) on PATH. Python stdlib only.
"""
import argparse
import hashlib
import json
import random
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
USER_AGENT = "guetzli-benchmark/1.0 (corpus fetcher)"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def magick(*args):
    subprocess.run(["magick", *map(str, args)], check=True)


def download(url, dest, attempts=6):
    """Download to <dest>.part and rename; back off on 429/5xx (Wikimedia rate-limits)."""
    part = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    for attempt in range(attempts):
        try:
            with urllib.request.urlopen(req, timeout=120) as r, open(part, "wb") as f:
                shutil.copyfileobj(r, f)
            part.replace(dest)
            return
        except urllib.error.HTTPError as err:
            if err.code != 429 and err.code < 500 or attempt == attempts - 1:
                raise
            wait = int(err.headers.get("Retry-After") or 0) or 10 * 2 ** attempt
            print(f"  HTTP {err.code}, retrying in {wait}s", file=sys.stderr)
            time.sleep(wait)


# --------------------------------------------------------------------------
# Synthetic images. Rendered from SVG so they look like real UI / chart /
# document output (anti-aliased text, thin lines, flat fills, gradients).
# --------------------------------------------------------------------------

def svg_doc(w, h, body, bg="#ffffff"):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" '
            f'viewBox="0 0 {w} {h}"><rect width="100%" height="100%" fill="{bg}"/>'
            f'{body}</svg>')


def esc(s):
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def gen_text():
    text = (REPO / "LICENSE").read_text(encoding="utf-8").splitlines()
    lines, y, body = [l for l in text if l.strip()][:52], 40, []
    body.append('<text x="40" y="28" font-family="sans-serif" font-size="20" '
                'font-weight="bold" fill="#111">Apache License 2.0 (excerpt)</text>')
    for i, line in enumerate(lines):
        y += 18
        size = 13 if i % 9 else 15
        body.append(f'<text x="40" y="{y}" font-family="serif" font-size="{size}" '
                    f'fill="#222">{esc(line.strip())}</text>')
    return svg_doc(1000, y + 30, "".join(body))


def gen_code():
    src = (REPO / "app" / "main.cpp").read_text(encoding="utf-8").splitlines()[:48]
    kw = ("#include", "int ", "return", "namespace", "const", "auto", "if ", "for ",
          "struct", "class", "void", "try", "catch")
    body = ['<rect x="0" y="0" width="56" height="100%" fill="#252526"/>']
    y = 24
    for n, line in enumerate(src, 1):
        s = line.rstrip()
        stripped = s.lstrip()
        if stripped.startswith("//"):
            col = "#6a9955"
        elif any(stripped.startswith(k) for k in kw):
            col = "#569cd6"
        elif '"' in s:
            col = "#ce9178"
        else:
            col = "#d4d4d4"
        body.append(f'<text x="46" y="{y}" text-anchor="end" font-family="monospace" '
                    f'font-size="13" fill="#858585">{n}</text>')
        body.append(f'<text x="68" y="{y}" font-family="monospace" font-size="13" '
                    f'fill="{col}" xml:space="preserve">{esc(s)}</text>')
        y += 18
    return svg_doc(1100, y + 10, "".join(body), bg="#1e1e1e")


def gen_ui():
    b = ['<defs><linearGradient id="hdr" x1="0" y1="0" x2="1" y2="1">'
         '<stop offset="0" stop-color="#4f46e5"/><stop offset="1" stop-color="#06b6d4"/>'
         '</linearGradient><linearGradient id="bg" x1="0" y1="0" x2="0" y2="1">'
         '<stop offset="0" stop-color="#f8fafc"/><stop offset="1" stop-color="#e2e8f0"/>'
         '</linearGradient></defs>',
         '<rect width="100%" height="100%" fill="url(#bg)"/>',
         '<rect x="0" y="0" width="1200" height="72" fill="url(#hdr)"/>',
         '<text x="32" y="46" font-family="sans-serif" font-size="26" font-weight="bold" '
         'fill="#fff">Dashboard</text>',
         '<rect x="0" y="72" width="220" height="728" fill="#0f172a"/>']
    for i, item in enumerate(["Overview", "Images", "Encoders", "Reports", "Settings"]):
        y = 120 + i * 44
        if i == 1:
            b.append(f'<rect x="12" y="{y - 26}" width="196" height="36" rx="8" fill="#334155"/>')
        b.append(f'<text x="32" y="{y}" font-family="sans-serif" font-size="16" '
                 f'fill="#cbd5e1">{item}</text>')
    rnd = random.Random(7)
    for c in range(3):
        x = 250 + c * 310
        b.append(f'<rect x="{x}" y="100" width="290" height="140" rx="14" fill="#fff" '
                 f'stroke="#cbd5e1"/>')
        b.append(f'<text x="{x + 20}" y="136" font-family="sans-serif" font-size="14" '
                 f'fill="#64748b">Metric {c + 1}</text>')
        b.append(f'<text x="{x + 20}" y="186" font-family="sans-serif" font-size="38" '
                 f'font-weight="bold" fill="#0f172a">{rnd.randint(100, 999)}.{rnd.randint(0, 9)}</text>')
        b.append(f'<rect x="{x + 20}" y="208" width="{rnd.randint(80, 250)}" height="8" '
                 f'rx="4" fill="#{["22c55e", "f97316", "6366f1"][c]}"/>')
    b.append('<rect x="250" y="270" width="910" height="480" rx="14" fill="#fff" stroke="#cbd5e1"/>')
    for r in range(11):
        y = 310 + r * 40
        weight = "bold" if r == 0 else "normal"
        if r % 2 == 0 and r:
            b.append(f'<rect x="251" y="{y - 26}" width="908" height="40" fill="#f1f5f9"/>')
        cells = (["File", "Encoder", "Size", "Score"] if r == 0 else
                 [f"image_{r:02d}.png", ["guetzli", "jpegli", "mozjpeg"][r % 3],
                  f"{rnd.randint(20, 900)} KB", f"{rnd.uniform(70, 95):.2f}"])
        for k, cell in enumerate(cells):
            b.append(f'<text x="{280 + k * 220}" y="{y}" font-family="sans-serif" '
                     f'font-size="15" font-weight="{weight}" fill="#1e293b">{cell}</text>')
    b.append('<rect x="1000" y="700" width="140" height="36" rx="18" fill="#4f46e5"/>'
             '<text x="1070" y="724" text-anchor="middle" font-family="sans-serif" '
             'font-size="15" fill="#fff">Export</text>')
    return "".join([f'<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="800">'] + b + ["</svg>"])


def gen_chart():
    rnd = random.Random(3)
    w, h, l, t, r, btm = 1000, 640, 80, 60, 40, 80
    pw, ph = w - l - r, h - t - btm
    b = ['<text x="500" y="36" text-anchor="middle" font-family="sans-serif" font-size="22" '
         'font-weight="bold" fill="#222">Encoded size vs. quality</text>']
    for i in range(6):
        y = t + ph - i * ph / 5
        b.append(f'<line x1="{l}" y1="{y}" x2="{w - r}" y2="{y}" stroke="#ddd" stroke-width="1"/>')
        b.append(f'<text x="{l - 10}" y="{y + 5}" text-anchor="end" font-family="sans-serif" '
                 f'font-size="13" fill="#444">{i * 20}</text>')
    n = 12
    for i in range(n):
        x = l + (i + 0.5) * pw / n
        bh = rnd.uniform(0.2, 0.9) * ph
        b.append(f'<rect x="{x - 14}" y="{t + ph - bh}" width="28" height="{bh}" fill="#93c5fd"/>')
        b.append(f'<text x="{x}" y="{t + ph + 22}" text-anchor="middle" font-family="sans-serif" '
                 f'font-size="13" fill="#444">Q{50 + i * 4}</text>')
    for color, k in (("#dc2626", 0.8), ("#16a34a", 0.6), ("#7c3aed", 0.45)):
        pts = " ".join(f"{l + (i + 0.5) * pw / n:.1f},{t + ph - ph * min(0.95, k * (0.3 + i / n) + rnd.uniform(-0.03, 0.03)):.1f}"
                       for i in range(n))
        b.append(f'<polyline points="{pts}" fill="none" stroke="{color}" stroke-width="2.5"/>')
    b.append(f'<line x1="{l}" y1="{t}" x2="{l}" y2="{t + ph}" stroke="#222" stroke-width="1.5"/>'
             f'<line x1="{l}" y1="{t + ph}" x2="{w - r}" y2="{t + ph}" stroke="#222" stroke-width="1.5"/>')
    return svg_doc(w, h, "".join(b))


def render_svg(svg, dest, tmpdir):
    svg_path = tmpdir / (dest.stem + ".svg")
    svg_path.write_text(svg, encoding="utf-8")
    magick("-background", "white", svg_path, "-flatten", dest)


def generate(entry, origdir, tmpdir):
    kind = entry["generate"]
    dest = origdir / f"{entry['name']}.png"
    if kind == "grain":
        base = origdir / f"{entry['base']}.png"
        # Luma-ish grain: monochrome Gaussian noise, fixed seed, overlay-blended.
        magick(base, "(", "+clone", "-seed", "1234", "-fill", "gray50", "-colorize", "100",
               "-attenuate", "1.6", "+noise", "Gaussian", "-colorspace", "Gray", ")",
               "-compose", "Overlay", "-composite", dest)
    elif kind == "logo":
        magick("-background", "white", "-density", "600", REPO / "guetzli.svg",
               "-resize", "1024x1024", "-gravity", "center", "-extent", "1100x1100",
               "-flatten", dest)
    else:
        svg = {"text": gen_text, "code": gen_code, "ui": gen_ui, "chart": gen_chart}[kind]()
        render_svg(svg, dest, tmpdir)
    return dest


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=HERE / "corpus")
    ap.add_argument("--pin", action="store_true", help="write downloaded sha256 values into corpus.json")
    ap.add_argument("--only", nargs="*", help="process only these image names")
    args = ap.parse_args()

    spec_path = HERE / "corpus.json"
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    origdir = args.out / "originals"
    tmpdir = args.out / "tmp"
    origdir.mkdir(parents=True, exist_ok=True)
    tmpdir.mkdir(exist_ok=True)

    entries = spec["images"]
    if args.only:
        wanted = set(args.only)
        entries = [e for e in entries if e["name"] in wanted]
    # Downloads first: grain images are derived from Kodak originals.
    entries = sorted(entries, key=lambda e: "generate" in e)

    manifest, pinned = [], False
    for e in entries:
        name = e["name"]
        orig = origdir / f"{name}.png"
        if "url" in e:
            if not orig.exists():
                print(f"download {name}", file=sys.stderr)
                download(e["url"], orig)
                time.sleep(5)  # be polite: upload.wikimedia.org answers bursts with 429
            digest = sha256(orig)
            if e.get("sha256") and e["sha256"] != digest:
                sys.exit(f"sha256 mismatch for {name}: {digest} != {e['sha256']}")
            if args.pin and e.get("sha256") != digest:
                e["sha256"], pinned = digest, True
        elif "file" in e:
            # Local, non-distributed images (e.g. mycorpus/): skipped when absent
            # so the public part of the corpus stays reproducible on its own.
            src = HERE / e["file"]
            if not src.exists():
                print(f"skip {name}: {e['file']} not present", file=sys.stderr)
                continue
            print(f"local {name}", file=sys.stderr)
            if e.get("downscale"):
                # Lossy or huge sources: a Lanczos downscale averages away the
                # source's own JPEG artifacts (and keeps Guetzli runs short).
                magick(src, "-colorspace", "RGB", "-filter", "Lanczos",
                       "-resize", f"{100 / e['downscale']:g}%", "-colorspace", "sRGB", orig)
            else:
                shutil.copyfile(src, orig)
            digest = sha256(src)
        else:
            print(f"generate {name}", file=sys.stderr)
            generate(e, origdir, tmpdir)
            digest = sha256(orig)

        ppm, png = args.out / f"{name}.ppm", args.out / f"{name}.png"
        # Normalize: drop alpha onto white, strip profiles, 8-bit sRGB RGB.
        magick(orig, "-background", "white", "-alpha", "remove", "-alpha", "off",
               "-colorspace", "sRGB", "-type", "TrueColor", "-depth", "8", "-strip", ppm)
        magick(ppm, "-define", "png:color-type=2", "-strip", png)
        dims = subprocess.run(["magick", "identify", "-format", "%w %h", str(ppm)],
                              check=True, capture_output=True, text=True).stdout.split()
        manifest.append({"name": name, "category": e["category"],
                         "width": int(dims[0]), "height": int(dims[1]),
                         "license": e.get("license", "generated (this repository)"),
                         "source": e.get("page", e.get("url", f"local: {e['file']}" if "file" in e
                                                          else f"generated: {e.get('generate')}")),
                         "sha256_original": digest, "sha256_ppm": sha256(ppm)})

    shutil.rmtree(tmpdir, ignore_errors=True)
    # With --only, keep the manifest entries of images not processed this time.
    old = args.out / "manifest.json"
    if args.only and old.exists():
        done = {m["name"] for m in manifest}
        manifest += [m for m in json.loads(old.read_text(encoding="utf-8")) if m["name"] not in done]
    order = {e["name"]: i for i, e in enumerate(spec["images"])}
    manifest.sort(key=lambda m: order[m["name"]])
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    if pinned:
        spec_path.write_text(json.dumps(spec, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print("pinned sha256 values in corpus.json", file=sys.stderr)
    print(f"{len(manifest)} images in {args.out}", file=sys.stderr)


if __name__ == "__main__":
    main()
