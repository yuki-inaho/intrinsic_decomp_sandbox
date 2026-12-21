"""Low-light evaluation of every method (workdoc §2.2, fixed before tuning).

1. Stripe test: synthetic.lowlight_stripes() (illumination ratio 8, reflectance stripes
   2 px wide with ratio 2). Each method's decomposition is relit with enhance.relight
   (γ = 2.2) and measured with metrics.lowlight_stripe_metrics; the control is a global
   gamma. Proposed target (SC-4): star2020 and jiep2017 each reach an illumination ratio
   ≤ 3.0 and a dark-side stripe contrast ≥ 1.6.
2. The 12 synthetic ground-truth scenes (seeds 0-11, 256×256): si-MSE of R and S for
   the three methods and the baselines B1, B2 (measurement only).
3. The four CGIntrinsics samples in data/cgintrinsics (if present): si-MSE of R
   (measurement only).
Writes one JSON file.
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

import intrinsic_decomp as idc
from intrinsic_decomp import baselines, datasets, enhance, metrics, synthetic

ROOT = Path(__file__).resolve().parents[1]
TARGET = {"illumination_ratio_max": 3.0, "stripe_contrast_min": 1.6, "methods": ["star2020", "jiep2017"]}


def stripe_test(h: int, w: int) -> dict:
    img = synthetic.lowlight_stripes(h, w)
    rows = {"input": metrics.lowlight_stripe_metrics(img), "global_gamma": None}
    rows["global_gamma"] = metrics.lowlight_stripe_metrics(enhance.global_gamma(img))
    iters = {}
    for m in idc.method_names():
        res = idc.decompose(img, m, backend="auto")
        rows[m] = metrics.lowlight_stripe_metrics(enhance.relight(res))
        iters[m] = res.iterations
    out = {k: {"illumination_ratio": v[0], "stripe_contrast": v[1]} for k, v in rows.items()}
    for m, it in iters.items():
        out[m]["iterations"] = it
    verdict = {
        m: out[m]["illumination_ratio"] <= TARGET["illumination_ratio_max"]
        and out[m]["stripe_contrast"] >= TARGET["stripe_contrast_min"]
        for m in TARGET["methods"]
    }
    return {"size": [h, w], "results": out, "target": TARGET, "meets_target": verdict}


def synthetic_scenes(n: int, size: int) -> dict:
    per_scene = []
    for seed in range(n):
        sc = synthetic.make_scene(seed, synthetic.KINDS[seed % 2], (size, size))
        row = {}
        for m in idc.method_names():
            res = idc.decompose(sc.image, m, backend="auto")
            row[m] = (
                metrics.si_mse(sc.reflectance, res.reflectance),
                metrics.si_mse(sc.shading, res.shading),
            )
        for name, fn in (
            ("B1_constant", baselines.constant_shading),
            ("B2_luminance", baselines.luminance_shading),
        ):
            r, s = fn(sc.image)
            row[name] = (metrics.si_mse(sc.reflectance, r), metrics.si_mse(sc.shading, s))
        per_scene.append(
            {
                "seed": seed,
                "kind": sc.kind,
                **{k: {"si_mse_r": a, "si_mse_s": b} for k, (a, b) in row.items()},
            }
        )
    names = [k for k in per_scene[0] if k not in ("seed", "kind")]
    median = {
        k: {
            "si_mse_r": statistics.median(s[k]["si_mse_r"] for s in per_scene),
            "si_mse_s": statistics.median(s[k]["si_mse_s"] for s in per_scene),
        }
        for k in names
    }
    return {"scenes": per_scene, "median": median, "size": [size, size]}


def cgintrinsics(root: Path) -> dict:
    try:
        samples = datasets.cgintrinsics_samples(root)
    except FileNotFoundError as e:
        return {"skipped": f"no data: {e}"}
    rows = []
    for smp in samples:
        row = {"scene": smp.scene, "frame": smp.frame}
        for m in idc.method_names():
            res = idc.decompose(smp.image, m, backend="auto")
            row[m] = metrics.si_mse(smp.reflectance, res.reflectance, smp.mask)
        rows.append(row)
    return {"samples": rows}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=ROOT / "docs" / "lowlight_eval.json")
    ap.add_argument("--stripes", default="96x256", help="HxW of the stripe test")
    ap.add_argument("--scenes", type=int, default=12)
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--cgintrinsics", type=Path, default=datasets.CGINTRINSICS_DIR)
    args = ap.parse_args(argv)
    h, w = (int(x) for x in args.stripes.split("x"))
    out = {
        "conditions": {
            "methods": idc.method_names(),
            "backend": "auto",
            "relight": "enhance.relight, gamma 2.2 (E = R * S^(1/2.2))",
            "params": {m: idc.get_method(m).params_type().as_dict() for m in idc.method_names()},
        },
        "stripes": stripe_test(h, w),
        "synthetic": synthetic_scenes(args.scenes, args.size),
        "cgintrinsics": cgintrinsics(args.cgintrinsics),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out["stripes"], indent=2))
    print(json.dumps(out["synthetic"]["median"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
