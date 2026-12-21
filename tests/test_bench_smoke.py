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


def test_bench_methods_script(tmp_path):
    cmd = [sys.executable, str(ROOT / "benchmarks" / "bench_methods.py"), "--out", str(tmp_path),
           "--height", "32", "--width", "40", "--repeats", "1", "--workers", "2"]  # fmt: skip
    subprocess.run(cmd, check=True, cwd=ROOT, capture_output=True)
    data = json.loads((tmp_path / "benchmark_methods.json").read_text())
    methods = {r["method"] for r in data["results"]}
    assert methods == {"fu2019", "star2020", "jiep2017"} and len(data["results"]) == 9
    assert set(data["meets_target"]) == {"star2020", "jiep2017"}
    assert "speed-up" in (tmp_path / "benchmark_methods.md").read_text()
