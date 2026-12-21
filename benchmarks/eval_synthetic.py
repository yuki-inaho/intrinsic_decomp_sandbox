"""Evaluation on synthetic ground truth (workdoc §2.4, fixed before tuning).

12 scenes (seeds 0-11, kinds alternating, 256×256 by default), the method with the
paper's default parameters versus two baselines (B1 constant shading, B2 luminance
shading), the over-exposure series (exposure 1.0/1.5/2.0/3.0 with clipping), specular
highlights, and the ablation A1-A5. Metrics: si-MSE and LMSE of reflectance and shading
against the ground truth. Writes one JSON file.
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

import numpy as np

import intrinsic_decomp as ifu
from intrinsic_decomp import baselines, metrics, synthetic

ROOT = Path(__file__).resolve().parents[1]
ABLATIONS = {
    "A1_no_fr": {"lambda_r": 0.0},
    "A2_l1": {"sparsity": "l1"},
    "A3_l2": {"sparsity": "l2"},
    "A4_no_fs": {"lambda_s": 0.0},
    "A5_no_fa": {"lambda_a": 0.0},
}


def scores(gt_r: np.ndarray, gt_s: np.ndarray, r: np.ndarray, s: np.ndarray) -> dict:
    return {
        "si_mse_r": metrics.si_mse(gt_r, r),
        "si_mse_s": metrics.si_mse(gt_s, s),
        "lmse_r": metrics.lmse(gt_r, r),
        "lmse_s": metrics.lmse(gt_s, s),
    }


def run_ours(img: np.ndarray, backend: str, **overrides) -> tuple[np.ndarray, np.ndarray, dict]:
    res = ifu.decompose(img, params=ifu.Fu2019Params(**overrides), backend=backend)
    return res.reflectance, res.shading, {"iterations": res.iterations, "converged": res.converged}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=ROOT / "docs" / "synthetic_eval.json")
    ap.add_argument("--scenes", type=int, default=12)
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--backend", default="go-soa64", help="float64 Go backend (matches the NumPy reference)")
    args = ap.parse_args(argv)

    size = (args.size, args.size)
    scenes = [synthetic.make_scene(seed, synthetic.KINDS[seed % 2], size) for seed in range(args.scenes)]
    out: dict = {
        "conditions": {
            "scenes": args.scenes,
            "size": list(size),
            "backend": args.backend,
            "params": ifu.Fu2019Params().as_dict(),
            "exposures": list(synthetic.EXPOSURES),
            "highlight_strength": 1.0,
            "metrics": "si-MSE (one global scale), LMSE window 20 step 10",
        },
        "scenes": [],
        "overexposure": [],
        "highlights": [],
        "ablation": [],
    }
    better = 0
    for sc in scenes:
        r, s, info = run_ours(sc.image, args.backend)
        methods = {"ours": {**scores(sc.reflectance, sc.shading, r, s), **info}}
        for name, fn in (
            ("B1_constant", baselines.constant_shading),
            ("B2_luminance", baselines.luminance_shading),
        ):
            br, bs = fn(sc.image)
            methods[name] = scores(sc.reflectance, sc.shading, br, bs)
        win = methods["ours"]["si_mse_r"] < min(
            methods["B1_constant"]["si_mse_r"], methods["B2_luminance"]["si_mse_r"]
        )
        better += int(win)
        out["scenes"].append({"seed": sc.seed, "kind": sc.kind, "methods": methods, "ours_beats_both_r": win})

        for e in synthetic.EXPOSURES:
            img, frac = synthetic.overexpose(sc.image, e)
            r, s, info = run_ours(img, args.backend)
            b2r, b2s = baselines.luminance_shading(img)
            out["overexposure"].append(
                {
                    "seed": sc.seed,
                    "exposure": e,
                    "clipped_fraction": frac,
                    "ours": {**scores(sc.reflectance, sc.shading, r, s), **info},
                    "B2_luminance": scores(sc.reflectance, sc.shading, b2r, b2s),
                }
            )
        img, frac = synthetic.add_highlights(sc, strength=1.0)
        r, s, info = run_ours(img, args.backend)
        out["highlights"].append(
            {
                "seed": sc.seed,
                "clipped_fraction": frac,
                "ours": {**scores(sc.reflectance, sc.shading, r, s), **info},
            }
        )
        for name, kw in ABLATIONS.items():
            r, s, info = run_ours(sc.image, args.backend, **kw)
            out["ablation"].append(
                {
                    "seed": sc.seed,
                    "variant": name,
                    "params": kw,
                    **scores(sc.reflectance, sc.shading, r, s),
                    **info,
                }
            )

    def med(rows, key):
        return statistics.median(x[key] for x in rows)

    ours_rows = [x["methods"]["ours"] for x in out["scenes"]]
    out["summary"] = {
        "sc3_scenes_better_than_both_baselines": better,
        "sc3_threshold": (args.scenes // 2) + 1,
        "sc3_met": better >= (args.scenes // 2) + 1,
        "median_si_mse_r": {
            m: med([x["methods"][m] for x in out["scenes"]], "si_mse_r")
            for m in ("ours", "B1_constant", "B2_luminance")
        },
        "median_si_mse_s": {
            m: med([x["methods"][m] for x in out["scenes"]], "si_mse_s")
            for m in ("ours", "B1_constant", "B2_luminance")
        },
        "median_iterations": med(ours_rows, "iterations"),
        "all_converged": all(x["converged"] for x in ours_rows),
        "overexposure_median_si_mse_r": {
            str(e): med([x["ours"] for x in out["overexposure"] if x["exposure"] == e], "si_mse_r")
            for e in synthetic.EXPOSURES
        },
        "overexposure_median_clipped": {
            str(e): statistics.median(
                x["clipped_fraction"] for x in out["overexposure"] if x["exposure"] == e
            )
            for e in synthetic.EXPOSURES
        },
        "ablation_median_si_mse_r": {
            **{"full": med(ours_rows, "si_mse_r")},
            **{k: med([a for a in out["ablation"] if a["variant"] == k], "si_mse_r") for k in ABLATIONS},
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2), encoding="utf8")
    print(json.dumps(out["summary"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
