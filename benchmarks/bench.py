"""Benchmark every available backend on the same input (workdoc §2.4).

Input: synthetic scene seed 0 ("patches") at H×W; tolerances disabled so that every
backend runs exactly --iters iterations; --warmup untimed runs, then --repeats timed runs
of intrinsic_decomp.decompose() (wall clock of the whole call, including the conversion to
and from the Go core). Thread scaling is measured for go-parallel and the fastest Go
backend. Writes benchmark.json, benchmark.md and benchmark.png into --out.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import subprocess
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import intrinsic_decomp as ifu  # noqa: E402
from intrinsic_decomp import _native, synthetic  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]

DESCRIPTIONS = {
    "numpy": "NumPy reference (float64, pocketfft rfft2)",
    "go-naive": "Go float64, complex128 row/column FFT, 1 goroutine",
    "go-parallel": "go-naive + goroutines",
    "go-soa64": "SoA planes + batched FFT + real-pair packing + cache blocking, float64",
    "go-soa32": "go-soa64 in float32",
    "go-avx2": "go-soa32 + AVX2/FMA assembly kernels",
    "go-avx512": "go-soa32 + AVX-512F assembly kernels",
}


def machine_info() -> dict:
    cpu = platform.processor()
    flags: list[str] = []
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                cpu = line.split(":", 1)[1].strip()
            if line.startswith("flags"):
                have = set(line.split(":", 1)[1].split())
                flags = [f for f in ("avx", "avx2", "fma", "avx512f") if f in have]
                break
    except OSError:
        pass

    def run(cmd: list[str]) -> str:
        try:
            return subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT, check=True).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            return "unknown"

    return {
        "cpu": cpu,
        "cpu_count": os.cpu_count(),
        "simd_flags": flags,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "go": run(["go", "version"]),
        "library_version": _native.version(),
        "git_commit": run(["git", "rev-parse", "--short", "HEAD"]),
        "git_dirty": run(["git", "status", "--porcelain"]) not in ("", "unknown"),
    }


def time_backend(img, params, backend, workers, warmup, repeats) -> dict:
    for _ in range(warmup):
        ifu.decompose(img, params=params, backend=backend, workers=workers)
    times = []
    res = None
    for _ in range(repeats):
        t0 = time.perf_counter()
        res = ifu.decompose(img, params=params, backend=backend, workers=workers)
        times.append(time.perf_counter() - t0)
    return {
        "backend": backend,
        "workers": res.workers,
        "iterations": res.iterations,
        "times_s": times,
        "median_s": statistics.median(times),
        "min_s": min(times),
        "max_s": max(times),
    }


def write_markdown(data: dict, path: Path) -> None:
    c, m = data["conditions"], data["machine"]
    base = next(r for r in data["results"] if r["backend"] == "numpy")["median_s"]
    lines = [
        "# Backend benchmark",
        "",
        f"Input: synthetic scene seed 0 (patches), {c['height']}×{c['width']}, {c['iters']} iterations "
        f"(tolerances off), {c['warmup']} warm-up + {c['repeats']} timed runs, median of wall clock of "
        f"`intrinsic_decomp.decompose()`, {c['workers']} workers.",
        f"Machine: {m['cpu']}, {m['cpu_count']} CPUs, SIMD {', '.join(m['simd_flags'])}; {m['go']}; "
        f"NumPy {m['numpy']}; commit {m['git_commit']}{' (dirty)' if m['git_dirty'] else ''}.",
        "",
        "| backend | what it adds | median [s] | min–max [s] | per iteration [ms] | speed-up vs numpy |",
        "| :--- | :--- | ---: | ---: | ---: | ---: |",
    ]
    for r in data["results"]:
        lines.append(
            f"| {r['backend']} | {DESCRIPTIONS[r['backend']]} | {r['median_s']:.3f} | "
            f"{r['min_s']:.3f}–{r['max_s']:.3f} | {1000 * r['median_s'] / r['iterations']:.1f} | "
            f"{base / r['median_s']:.2f}× |"
        )
    lines += [
        "",
        "## Thread scaling",
        "",
        "| backend | workers | median [s] | speed-up vs 1 worker |",
        "| :--- | ---: | ---: | ---: |",
    ]
    for b in sorted({s["backend"] for s in data["scaling"]}):
        rows = [s for s in data["scaling"] if s["backend"] == b]
        one = next(s for s in rows if s["workers"] == min(x["workers"] for x in rows))["median_s"]
        for s in rows:
            lines.append(f"| {b} | {s['workers']} | {s['median_s']:.3f} | {one / s['median_s']:.2f}× |")
    path.write_text("\n".join(lines) + "\n", encoding="utf8")


def write_plot(data: dict, path: Path) -> None:
    names = [r["backend"] for r in data["results"]]
    med = [r["median_s"] for r in data["results"]]
    err = [
        [r["median_s"] - r["min_s"] for r in data["results"]],
        [r["max_s"] - r["median_s"] for r in data["results"]],
    ]
    fig, ax = plt.subplots(figsize=(7, 3.6))
    colors = ["#888888"] + ["#4C78A8"] * (len(names) - 1)
    ax.barh(names, med, xerr=err, color=colors)
    ax.invert_yaxis()
    ax.set_xscale("log")
    ax.set_xlabel("wall time per decomposition [s] (log scale)")
    c = data["conditions"]
    ax.set_title(f"{c['height']}×{c['width']}, {c['iters']} iterations, {c['workers']} workers")
    for i, v in enumerate(med):
        ax.text(v * 1.05, i, f"{v:.2f} s", va="center", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=ROOT / "docs")
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--scaling-threads", default="1,2,4")
    args = ap.parse_args(argv)

    img = synthetic.make_scene(0, "patches", size=(args.height, args.width)).image
    params = ifu.Fu2019Params(max_iter=args.iters, eps_r=0.0, eps_s=0.0)
    backends = ifu.available_backends()
    results = []
    for b in backends:
        results.append(time_backend(img, params, b, args.workers, args.warmup, args.repeats))
        print(f"{b:12s} median {results[-1]['median_s']:.3f} s", flush=True)
    go_results = [r for r in results if r["backend"] != "numpy"]
    fastest = min(go_results, key=lambda r: r["median_s"])["backend"]
    scaling = []
    for b in dict.fromkeys(["go-parallel", fastest]):
        for t in [int(x) for x in args.scaling_threads.split(",")]:
            r = time_backend(img, params, b, t, args.warmup, args.repeats)
            scaling.append({"backend": b, "workers": t, "median_s": r["median_s"], "times_s": r["times_s"]})
            print(f"scaling {b:12s} workers={t} median {r['median_s']:.3f} s", flush=True)
    data = {
        "conditions": {
            "height": args.height,
            "width": args.width,
            "iters": args.iters,
            "warmup": args.warmup,
            "repeats": args.repeats,
            "workers": args.workers,
            "input": "synthetic.make_scene(0, 'patches')",
            "timing": "wall clock of intrinsic_decomp.decompose(), time.perf_counter",
        },
        "machine": machine_info(),
        "results": results,
        "fastest_go_backend": fastest,
        "scaling": scaling,
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "benchmark.json").write_text(json.dumps(data, indent=2), encoding="utf8")
    write_markdown(data, args.out / "benchmark.md")
    write_plot(data, args.out / "benchmark.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
