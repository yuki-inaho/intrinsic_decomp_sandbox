"""The committed notebook must be executed, without errors, with its figures."""

import json
from pathlib import Path

NB = Path(__file__).resolve().parents[1] / "notebooks" / "intrinsic_decomp_demo.ipynb"


def test_notebook_is_executed_without_errors():
    nb = json.loads(NB.read_text(encoding="utf8"))
    code = [c for c in nb["cells"] if c["cell_type"] == "code"]
    assert len(code) >= 10
    assert all(c.get("execution_count") for c in code), "some code cells were not executed"
    outputs = [o for c in code for o in c.get("outputs", [])]
    assert not [o for o in outputs if o.get("output_type") == "error"]
    pngs = [o for o in outputs if "image/png" in o.get("data", {})]
    assert len(pngs) >= 10


def test_notebook_has_all_sections():
    nb = json.loads(NB.read_text(encoding="utf8"))
    text = "".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "markdown")
    for i in range(1, 16):
        assert f"## {i}." in text


def test_notebook_compares_every_method():
    nb = json.loads(NB.read_text(encoding="utf8"))
    src = "".join("".join(c["source"]) for c in nb["cells"])
    for name in ("fu2019", "star2020", "jiep2017", "relight", "global_gamma", "benchmark_methods.json"):
        assert name in src, name
