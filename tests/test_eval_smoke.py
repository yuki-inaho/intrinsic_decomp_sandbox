import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_eval_script_writes_json(tmp_path):
    out = tmp_path / "eval.json"
    cmd = [
        sys.executable,
        str(ROOT / "benchmarks" / "eval_synthetic.py"),
        "--out",
        str(out),
        "--scenes",
        "2",
        "--size",
        "48",
    ]
    subprocess.run(cmd, check=True, cwd=ROOT)
    data = json.loads(out.read_text())
    assert len(data["scenes"]) == 2
    for sc in data["scenes"]:
        assert set(sc["methods"]) == {"ours", "B1_constant", "B2_luminance"}
        for m in sc["methods"].values():
            assert {"si_mse_r", "si_mse_s", "lmse_r", "lmse_s"} <= set(m)
    assert {e["exposure"] for e in data["overexposure"]} == {1.0, 1.5, 2.0, 3.0}
    assert len(data["highlights"]) == 2
    assert {a["variant"] for a in data["ablation"]} == {"A1_no_fr", "A2_l1", "A3_l2", "A4_no_fs", "A5_no_fa"}
    assert "sc3_scenes_better_than_both_baselines" in data["summary"]


def test_lowlight_eval_script_writes_json(tmp_path):
    out = tmp_path / "lowlight.json"
    cmd = [
        sys.executable,
        str(ROOT / "benchmarks" / "eval_lowlight.py"),
        "--out",
        str(out),
        "--stripes",
        "16x64",
        "--scenes",
        "2",
        "--size",
        "32",
        "--cgintrinsics",
        str(tmp_path / "none"),
    ]
    subprocess.run(cmd, check=True, cwd=ROOT, capture_output=True)
    data = json.loads(out.read_text())
    res = data["stripes"]["results"]
    assert {"input", "global_gamma", "fu2019", "star2020", "jiep2017"} <= set(res)
    assert set(data["stripes"]["meets_target"]) == {"star2020", "jiep2017"}
    assert len(data["synthetic"]["scenes"]) == 2
    assert set(data["synthetic"]["median"]) == {
        "fu2019",
        "star2020",
        "jiep2017",
        "B1_constant",
        "B2_luminance",
    }
    assert data["cgintrinsics"]["skipped"].startswith("no data")
