#!/usr/bin/env python3
"""Turn bench.py results into the tables and charts in docs/benchmarks.md.

Method: for each image and encoder (the 4:2:0 default and -444 sweeps of
libjpeg-turbo / MozJPEG are pooled, so each gets its better chroma mode), the (quality metric, bits per pixel) points
of the sweep are reduced to their monotone envelope and linearly interpolated
in (metric, log bpp). That gives the file size each encoder needs to reach a
given score on that image. Sizes are compared only on images where every
encoder reaches the target (Guetzli cannot go below quality 84), and averaged
as a geometric mean of the per-image ratio to libjpeg-turbo.

docs/benchmarks.md is hand-written; this script only rewrites the regions
between <!-- BEGIN:name --> and <!-- END:name --> markers, and the SVG charts
in docs/benchmarks/. Running it twice on the same CSV gives the same output.
"""
import argparse
import csv
import json
import math
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent

ENCODERS = ["libjpeg-turbo", "mozjpeg", "jpegli", "guetzli"]
LABELS = {"libjpeg-turbo": "libjpeg-turbo", "mozjpeg": "MozJPEG", "jpegli": "jpegli", "guetzli": "Guetzli"}
COLORS = {"libjpeg-turbo": "#6b7280", "mozjpeg": "#2563eb", "jpegli": "#16a34a", "guetzli": "#dc2626"}
CATEGORIES = ["photo", "screen", "art", "grain", "aerial", "game-art", "game-ui"]
PUBLIC = {"photo", "screen", "art", "grain"}  # reproducible from corpus.json
CAT_LABELS = {"photo": "Photos (Kodak)", "screen": "Screenshots / text / UI",
              "art": "Line art / diagrams / charts", "grain": "Grainy photos",
              "aerial": "Aerial photos (private)", "game-art": "Game art (private)",
              "game-ui": "Game UI screenshots (private)", "all": "All images"}
SSIM_TARGETS = [70, 80, 85, 90]
BA_TARGETS = [1.2, 1.0, 0.8, 0.6]
BA_MAX_TARGETS = [2.5, 2.0, 1.5, 1.2]
BA_GUETZLI_TARGETS = [2.5, 2.0, 1.5, 1.2]


def encoder_of(name):
    """libjpeg-turbo-444 -> libjpeg-turbo: both chroma modes feed one curve."""
    return name[:-4] if name.endswith("-444") else name


def load(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def curves(rows, metric):
    """{(image, encoder): [(metric, log_bpp), ...]} as a monotone envelope.

    Higher metric must mean better; callers negate butteraugli."""
    pts = defaultdict(list)
    for r in rows:
        m = float(r[metric])
        if metric.startswith("butteraugli"):
            m = -m
        pts[(r["image"], encoder_of(r["encoder"]))].append((float(r["bpp"]), m))
    out = {}
    for key, p in pts.items():
        p.sort()
        env, best = [], -math.inf
        for bpp, m in p:  # keep only points that improve the score as size grows
            if m > best:
                env.append((m, math.log(bpp)))
                best = m
        out[key] = env
    return out


def size_at(curve, target):
    """bpp needed to reach `target` on one image (None outside the swept range)."""
    if not curve or target < curve[0][0] or target > curve[-1][0]:
        return None
    for (m0, b0), (m1, b1) in zip(curve, curve[1:]):
        if m0 <= target <= m1:
            t = 0 if m1 == m0 else (target - m0) / (m1 - m0)
            return math.exp(b0 + t * (b1 - b0))
    return math.exp(curve[-1][1])


def geomean(xs):
    return math.exp(sum(math.log(x) for x in xs) / len(xs))


def matched_table(rows, images, metric, targets, label_fmt):
    cur = curves(rows, metric)
    sign = -1 if metric.startswith("butteraugli") else 1
    cats = [c for c in CATEGORIES if any(i["category"] == c for i in images)] + ["all"]
    head = ("| Content | Target | Images | " + " | ".join(LABELS[e] for e in ENCODERS) + " |\n"
            "|---|---|---:|" + "---:|" * len(ENCODERS) + "\n")
    lines = []
    for cat in cats:
        names = [i["name"] for i in images if cat == "all" or i["category"] == cat]
        for t in targets:
            per = []
            for n in names:
                sizes = {e: size_at(cur.get((n, e)), sign * t) for e in ENCODERS}
                if all(sizes.values()):
                    per.append(sizes)
            if not per:
                cells = ["—"] * len(ENCODERS)
            else:
                cells = []
                for e in ENCODERS:
                    g = geomean([s[e] for s in per])
                    rel = geomean([s[e] / s["libjpeg-turbo"] for s in per])
                    cells.append(f"{g:.2f} bpp" if e == "libjpeg-turbo" else f"{g:.2f} ({(rel - 1) * 100:+.0f}%)")
            lines.append(f"| {CAT_LABELS[cat]} | {label_fmt(t)} | {len(per)}/{len(names)} | "
                         + " | ".join(cells) + " |")
    return head + "\n".join(lines) + "\n"


def per_image_table(rows, images, target):
    cur = curves(rows, "ssimulacra2")
    out = ["| Image | Content | " + " | ".join(LABELS[e] for e in ENCODERS) + " | Smallest |",
           "|---|---|" + "---:|" * len(ENCODERS) + "---|"]
    for img in images:
        sizes = {e: size_at(cur.get((img["name"], e)), target) for e in ENCODERS}
        have = {e: s for e, s in sizes.items() if s}
        best = min(have, key=have.get) if have else None
        cells = [f"{sizes[e]:.2f}" if sizes[e] else "—" for e in ENCODERS]
        out.append(f"| {img['name']} | {img['category']} | " + " | ".join(cells)
                   + f" | {LABELS[best] if best else '—'} |")
    return "\n".join(out) + "\n"


def wins_summary(rows, images, target):
    cur = curves(rows, "ssimulacra2")
    wins = defaultdict(lambda: defaultdict(int))
    for img in images:
        sizes = {e: size_at(cur.get((img["name"], e)), target) for e in ENCODERS}
        if all(sizes.values()):
            wins[img["category"]][min(sizes, key=sizes.get)] += 1
    out = ["| Content | " + " | ".join(LABELS[e] for e in ENCODERS) + " |",
           "|---|" + "---:|" * len(ENCODERS)]
    for cat in CATEGORIES:
        if cat in wins:
            out.append(f"| {CAT_LABELS[cat]} | " + " | ".join(str(wins[cat][e]) for e in ENCODERS) + " |")
    return "\n".join(out) + "\n"


def speed_table(speed_rows):
    by = defaultdict(list)
    for r in speed_rows:
        by[r["encoder"]].append(float(r["seconds"]) / float(r["megapixels"]))
    order = ["libjpeg-turbo", "mozjpeg", "jpegli", "guetzli (cuda)", "guetzli (opencl)", "guetzli (c)"]
    names = {"guetzli (cuda)": "Guetzli, CUDA", "guetzli (opencl)": "Guetzli, OpenCL",
             "guetzli (c)": "Guetzli, CPU (`--c`)"}
    out = ["| Encoder | Setting | Median time per megapixel | vs. libjpeg-turbo |", "|---|---|---:|---:|"]
    base = statistics.median(by["libjpeg-turbo"]) if by.get("libjpeg-turbo") else None
    settings = {r["encoder"]: r["setting"] for r in speed_rows}
    for enc in order:
        if enc not in by:
            continue
        med = statistics.median(by[enc])
        t = f"{med * 1000:.0f} ms" if med < 10 else f"{med:.1f} s"
        rel = (f"{med / base:.1f}×" if med / base < 10 else f"{med / base:,.0f}×") if base else ""
        knob = "-d" if enc == "jpegli" else "q"
        out.append(f"| {names.get(enc, LABELS.get(enc, enc))} | {knob} {settings[enc]} | {t} | {rel} |")
    return "\n".join(out) + "\n"


# --------------------------------------------------------------------------
# SVG rate-distortion chart: geomean bpp vs ssimulacra2, one line per encoder.
# --------------------------------------------------------------------------

def rd_svg(rows, images, cat):
    cur = curves(rows, "ssimulacra2")
    names = [i["name"] for i in images if cat == "all" or i["category"] == cat]
    grid = [x / 2 for x in range(120, 187)]  # 60 .. 93
    series = {}
    for e in ENCODERS:
        pts = []
        for t in grid:
            # Per point: the images this encoder reaches; plotted only when that
            # is at least half of the category, so line ends aren't 1-image noise.
            sizes = [size_at(cur.get((n, e)), t) for n in names]
            base = [size_at(cur.get((n, "libjpeg-turbo")), t) for n in names]
            pair = [(s, b) for s, b in zip(sizes, base) if s and b]
            if len(pair) >= max(1, len(names) // 2):
                pts.append((t, geomean([s for s, _ in pair])))
        series[e] = pts
    allv = [b for p in series.values() for _, b in p]
    if not allv:
        return None
    w, h, l, r, t_, b_ = 720, 420, 64, 150, 40, 48
    pw, ph = w - l - r, h - t_ - b_
    x0, x1 = grid[0], grid[-1]
    y0, y1 = 0, max(allv) * 1.05

    def X(v):
        return l + (v - x0) / (x1 - x0) * pw

    def Y(v):
        return t_ + ph - (v - y0) / (y1 - y0) * ph

    s = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" '
         'font-family="Segoe UI, Helvetica, Arial, sans-serif">',
         f'<rect width="{w}" height="{h}" fill="#ffffff"/>',
         f'<text x="{l}" y="24" font-size="15" font-weight="600" fill="#111">{CAT_LABELS[cat]}: '
         f'size needed for a given ssimulacra2 score</text>']
    step = 0.5 if y1 < 3 else 1 if y1 < 6 else 2
    v = 0.0
    while v <= y1:
        s.append(f'<line x1="{l}" x2="{l + pw}" y1="{Y(v):.1f}" y2="{Y(v):.1f}" stroke="#e5e7eb"/>')
        s.append(f'<text x="{l - 8}" y="{Y(v) + 4:.1f}" font-size="11" text-anchor="end" fill="#4b5563">{v:g}</text>')
        v += step
    for xv in range(60, 94, 5):
        s.append(f'<line x1="{X(xv):.1f}" x2="{X(xv):.1f}" y1="{t_}" y2="{t_ + ph}" stroke="#f3f4f6"/>')
        s.append(f'<text x="{X(xv):.1f}" y="{t_ + ph + 16}" font-size="11" text-anchor="middle" fill="#4b5563">{xv}</text>')
    s.append(f'<text x="{l + pw / 2}" y="{h - 8}" font-size="12" text-anchor="middle" fill="#374151">'
             'ssimulacra2 (higher = better quality)</text>')
    s.append(f'<text x="16" y="{t_ + ph / 2}" font-size="12" text-anchor="middle" fill="#374151" '
             f'transform="rotate(-90 16 {t_ + ph / 2})">bits per pixel (geomean)</text>')
    for i, e in enumerate(ENCODERS):
        pts = series[e]
        if len(pts) > 1:
            d = " ".join(f"{X(a):.1f},{Y(b):.1f}" for a, b in pts)
            s.append(f'<polyline points="{d}" fill="none" stroke="{COLORS[e]}" stroke-width="2.5"/>')
        ly = t_ + 20 + i * 22
        s.append(f'<line x1="{l + pw + 16}" x2="{l + pw + 40}" y1="{ly}" y2="{ly}" stroke="{COLORS[e]}" stroke-width="3"/>')
        s.append(f'<text x="{l + pw + 46}" y="{ly + 4}" font-size="12" fill="#111">{LABELS[e]}</text>')
    s.append("</svg>")
    return "\n".join(s) + "\n"


def replace_block(text, name, content):
    pat = re.compile(rf"(<!-- BEGIN:{name} -->\n).*?(<!-- END:{name} -->)", re.S)
    if not pat.search(text):
        print(f"warning: no block {name} in document", file=sys.stderr)
        return text
    return pat.sub(lambda m: m.group(1) + content + m.group(2), text)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", type=Path, default=HERE / "work" / "results.csv")
    ap.add_argument("--speed", type=Path, default=HERE / "work" / "speed.csv")
    ap.add_argument("--manifest", type=Path, default=HERE / "corpus" / "manifest.json")
    ap.add_argument("--doc", type=Path, default=REPO / "docs" / "benchmarks.md")
    ap.add_argument("--assets", type=Path, default=REPO / "docs" / "benchmarks")
    args = ap.parse_args()

    rows = load(args.results)
    images = json.loads(args.manifest.read_text(encoding="utf-8"))
    present = {r["image"] for r in rows}
    images = [i for i in images if i["name"] in present]

    blocks = {
        "ssimulacra2": matched_table(rows, images, "ssimulacra2", SSIM_TARGETS, lambda t: f"ssimulacra2 {t}"),
        "butteraugli": matched_table(rows, images, "butteraugli_p3", BA_TARGETS, lambda t: f"BA 3-norm {t:g}"),
        "butteraugli-guetzli": matched_table(rows, images, "butteraugli_guetzli", BA_GUETZLI_TARGETS,
                                             lambda t: f"Guetzli BA {t:g}"),
        "butteraugli-max": matched_table(rows, images, "butteraugli_max", BA_MAX_TARGETS, lambda t: f"BA max {t:g}"),
        "wins": wins_summary(rows, images, 85),
        "per-image": per_image_table(rows, images, 85),
        "corpus": "| Image | Content | Size | License | Source |\n|---|---|---|---|---|\n" + "\n".join(
            f"| {i['name']} | {i['category']} | {i['width']}×{i['height']} | {i['license']} | "
            + (f"[link]({i['source']})" if i["source"].startswith("http") else i["source"]) + " |"
            for i in images) + "\n",
    }
    if args.speed.exists():
        blocks["speed"] = speed_table(load(args.speed))

    args.assets.mkdir(parents=True, exist_ok=True)
    for cat in CATEGORIES + ["all"]:
        svg = rd_svg(rows, images, cat)
        if svg:
            (args.assets / f"rd-{cat}.svg").write_text(svg, encoding="utf-8")
    # Ship the raw data next to the charts so readers can redo the analysis.
    (args.assets / "results.csv").write_text(args.results.read_text(), encoding="utf-8")
    if args.speed.exists():
        (args.assets / "speed.csv").write_text(args.speed.read_text(), encoding="utf-8")

    if args.doc.exists():
        text = args.doc.read_text(encoding="utf-8")
        for name, content in blocks.items():
            text = replace_block(text, name, content)
        args.doc.write_text(text, encoding="utf-8")
    else:
        for name, content in blocks.items():
            print(f"## {name}\n\n{content}")


if __name__ == "__main__":
    main()
