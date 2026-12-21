"""Run time of every method on one low-light image (workdoc §2.2, SC-5).

Input: images.load("coffee") (CC0) resized to --height × --width and darkened with
synthetic.darken (0.25×, gamma 1.5). Default parameters of each method (each stops by its
own tolerance, so the iteration counts are reported). Backends: the NumPy reference, the
method's fastest Go backend with 1 goroutine and with --workers goroutines. --repeats timed
runs after one untimed run; the median wall clock of intrinsic_decomp.decompose() is
reported. Writes benchmark_methods.json and benchmark_methods.md into --out.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

from skimage.transform import resize

import intrinsic_decomp as idc
from intrinsic_decomp import images, synthetic

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks"))
from bench import machine_info  # noqa: E402

TARGET_SPEEDUP = 3.0  # SC-5: Go with --workers goroutines vs NumPy, star2020 and jiep2017


def timed(img, method: str, backend: str, workers: int, repeats: int) -> dict:
    idc.decompose(img, method, backend=backend, workers=workers)  # untimed (plans, page faults)
    times, res = [], None
    for _ in range(repeats):
        t0 = time.perf_counter()
        res = idc.decompose(img, method, backend=backend, workers=workers)
        times.append(time.perf_counter() - t0)
    return {
        "method": method,
        "backend": res.backend,
        "workers": res.workers,
        "iterations": res.iterations,
        "median_s": statistics.median(times),
        "times_s": times,
    }


def write_markdown(data: dict, path: Path) -> None:
    c = data["conditions"]
    lines = [
        f"# Run time per method ({c['height']}×{c['width']}, darkened coffee, default parameters)",
        "",
        f"Median of {c['repeats']} runs of `intrinsic_decomp.decompose()` after one untimed run. "
        f"CPU: {data['machine'].get('cpu', '?')}.",
        "",
        "| method | backend | workers | iterations | median [s] | speed-up vs numpy |",
        "| :--- | :--- | ---: | ---: | ---: | ---: |",
    ]
    for r in data["results"]:
        lines.append(
            f"| {r['method']} | {r['backend']} | {r['workers']} | {r['iterations']} | "
            f"{r['median_s']:.3f} | {r['speedup_vs_numpy']:.1f}× |"
        )
    lines += [
        "",
        f"SC-5 (Go with {c['workers']} workers ≥ {TARGET_SPEEDUP}× NumPy): {data['meets_target']}",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf8")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=ROOT / "docs")
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--repeats", type=int, default=3)
    args = ap.parse_args(argv)
    img = synthetic.darken(resize(images.load("coffee"), (args.height, args.width)))
    results = []
    for m in idc.method_names():
        fastest = idc.get_method(m).auto_order
        go = next(b for b in fastest if b in idc.available_backends(m))
        for backend, workers in (("numpy", 1), (go, 1), (go, args.workers)):
            r = timed(img, m, backend, workers, args.repeats)
            results.append(r)
            print(
                f"{m:9s} {backend:10s} w={workers} it={r['iterations']:3d} {r['median_s']:.3f} s", flush=True
            )
    base = {r["method"]: r["median_s"] for r in results if r["backend"] == "numpy"}
    for r in results:
        r["speedup_vs_numpy"] = base[r["method"]] / r["median_s"]
    meets = {
        r["method"]: r["speedup_vs_numpy"] >= TARGET_SPEEDUP
        for r in results
        if r["method"] in ("star2020", "jiep2017")
        and r["backend"] != "numpy"
        and r["workers"] == args.workers
    }
    data = {
        "conditions": {
            "height": args.height,
            "width": args.width,
            "workers": args.workers,
            "repeats": args.repeats,
            "input": "darken(resize(images.load('coffee'), (H, W)), 0.25, 1.5)",
            "timing": "wall clock of intrinsic_decomp.decompose(), time.perf_counter",
        },
        "machine": machine_info(),
        "results": results,
        "target_speedup": TARGET_SPEEDUP,
        "meets_target": meets,
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "benchmark_methods.json").write_text(json.dumps(data, indent=2) + "\n", encoding="utf8")
    write_markdown(data, args.out / "benchmark_methods.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
