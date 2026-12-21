"""Evaluation metrics for intrinsic images.

- ``si_mse``: scale-invariant MSE (Grosse et al., ICCV 2009). One scalar α is fitted for
  the whole array, because the decomposition I = R × S is only defined up to one global
  scale under white light.
- ``lmse``: local scale-invariant error of Grosse et al.: the sum of si-SSE over sliding
  windows, divided by the sum of squared ground truth over the same windows.
- ``whdr``: weighted human disagreement rate of the IIW benchmark (Bell et al., SIGGRAPH
  2014), the metric of the paper's Table 2, computed from IIW-format judgements.
"""

from __future__ import annotations

import numpy as np


def _sse_scaled(gt: np.ndarray, est: np.ndarray) -> float:
    """min_α ||gt - α·est||² for flattened arrays."""
    den = float(np.dot(est, est))
    alpha = float(np.dot(gt, est)) / den if den > 0 else 0.0
    d = gt - alpha * est
    return float(np.dot(d, d))


def si_mse(gt: np.ndarray, est: np.ndarray, mask: np.ndarray | None = None) -> float:
    """Scale-invariant mean squared error over the pixels where ``mask`` is True.

    ``mask`` has the spatial shape of ``gt`` (H×W) and is broadcast over channels.
    """
    gt = np.asarray(gt, dtype=np.float64)
    est = np.asarray(est, dtype=np.float64)
    if gt.shape != est.shape:
        raise ValueError(f"shape mismatch {gt.shape} vs {est.shape}")
    if mask is not None:
        m = np.asarray(mask, dtype=bool)
        if gt.ndim == 3:
            m = np.broadcast_to(m[..., None], gt.shape)
        g, e = gt[m], est[m]
    else:
        g, e = gt.ravel(), est.ravel()
    if g.size == 0:
        raise ValueError("empty mask")
    return _sse_scaled(g, e) / g.size


def lmse(gt: np.ndarray, est: np.ndarray, window: int = 20, step: int = 10) -> float:
    """Local mean squared error (Grosse et al. 2009), normalised by the ground-truth energy."""
    gt = np.asarray(gt, dtype=np.float64)
    est = np.asarray(est, dtype=np.float64)
    if gt.shape != est.shape:
        raise ValueError(f"shape mismatch {gt.shape} vs {est.shape}")
    h, w = gt.shape[:2]
    err = 0.0
    energy = 0.0
    for y in range(0, max(h - window, 0) + 1, step):
        for x in range(0, max(w - window, 0) + 1, step):
            g = gt[y : y + window, x : x + window].ravel()
            e = est[y : y + window, x : x + window].ravel()
            err += _sse_scaled(g, e)
            energy += float(np.dot(g, g))
    return err / energy if energy > 0 else 0.0


def whdr(reflectance: np.ndarray, judgements: dict, delta: float = 0.10) -> float:
    """Weighted human disagreement rate of a reflectance image against IIW judgements.

    ``judgements`` follows the IIW JSON format: ``intrinsic_points`` (id, x, y in [0, 1],
    opaque) and ``intrinsic_comparisons`` (point1, point2, darker in {"1", "2", "E"},
    darker_score as weight). Points that are not opaque and comparisons without a weight
    are skipped, as in the IIW reference code. A point's value is the mean of its RGB
    reflectance; point 1 is judged darker when l2 / l1 > 1 + delta.
    """
    r = np.asarray(reflectance, dtype=np.float64)
    rows, cols = r.shape[:2]
    points = {p["id"]: p for p in judgements["intrinsic_points"]}
    err_sum = 0.0
    weight_sum = 0.0
    for c in judgements["intrinsic_comparisons"]:
        weight = c.get("darker_score")
        if weight is None or c.get("darker") not in ("1", "2", "E"):
            continue
        p1, p2 = points[c["point1"]], points[c["point2"]]
        if not p1.get("opaque", True) or not p2.get("opaque", True):
            continue
        l1 = max(1e-10, float(np.mean(r[int(p1["y"] * rows), int(p1["x"] * cols)])))
        l2 = max(1e-10, float(np.mean(r[int(p2["y"] * rows), int(p2["x"] * cols)])))
        if l2 / l1 > 1.0 + delta:
            alg = "1"
        elif l1 / l2 > 1.0 + delta:
            alg = "2"
        else:
            alg = "E"
        if alg != c["darker"]:
            err_sum += weight
        weight_sum += weight
    if weight_sum == 0:
        raise ValueError("no usable judgements")
    return err_sum / weight_sum


def lowlight_stripe_metrics(enhanced: np.ndarray) -> tuple[float, float]:
    """Measures on an enhanced :func:`synthetic.lowlight_stripes` image (workdoc §2.2).

    Returns (illumination ratio, dark-side stripe contrast) of the channel mean:
    mean of the right quarter of columns / mean of the left quarter (the input has 4.79;
    a perfect decomposition relit with γ = 2.2 gives the same value as a global gamma,
    ≈ 2.04), and bright-stripe mean / dark-stripe mean within the left quarter (input
    2.03; a perfect decomposition keeps it at ≈ 2.01, a global gamma lowers it to ≈ 1.38).
    """
    e = np.asarray(enhanced, dtype=np.float64).mean(axis=2).mean(axis=0)
    q = e.size // 4
    bright = ((np.arange(e.size) // 2) % 2 == 1)[:q]
    left = e[:q]
    return float(e[-q:].mean() / left.mean()), float(left[bright].mean() / left[~bright].mean())
