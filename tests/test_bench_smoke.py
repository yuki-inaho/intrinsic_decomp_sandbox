import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_bench_script_writes_json_md_png(tmp_path):
    cmd = [
        sys.executable,
        str(ROOT / "benchmarks" / "bench.py"),
        "--out",
        str(tmp_path),
        "--height",
        "48",
        "--width",
        "64",
        "--iters",
        "2",
        "--repeats",
        "2",
        "--scaling-threads",
        "1,2",
    ]
    subprocess.run(cmd, check=True, cwd=ROOT)
    data = json.loads((tmp_path / "benchmark.json").read_text())
    names = [r["backend"] for r in data["results"]]
    assert "numpy" in names and "go-naive" in names
    for r in data["results"]:
        assert r["iterations"] == 2 and len(r["times_s"]) == 2 and r["median_s"] > 0
    assert data["conditions"]["height"] == 48 and data["machine"]["cpu_count"] >= 1
    assert data["scaling"] and {s["workers"] for s in data["scaling"]} == {1, 2}
    assert (tmp_path / "benchmark.md").read_text().count("|") > 10
    assert (tmp_path / "benchmark.png").stat().st_size > 1000
