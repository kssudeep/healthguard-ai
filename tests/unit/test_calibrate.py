"""
tests/unit/test_calibrate.py

scripts/calibrate_vision.py: threshold fitting and the calibration file it writes.
Scoring is replaced with fixed numbers.
"""
import csv
import importlib.util
import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np

from agents.vision_agent import agent as vision

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "calibrate_vision.py"
spec = importlib.util.spec_from_file_location("calibrate_vision", SCRIPT)
cal = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cal)


def _normals(n=400, seed=0):
    rng = np.random.default_rng(seed)
    s = rng.uniform(0.0, 0.45, (n, 14))
    s[:, 2] = rng.uniform(0.40, 0.70, n)   # one finding that fires on many normals, like Infiltration
    return s


def test_fit_reaches_target_and_respects_floor_and_ceiling():
    normals = _normals()
    t, q, spec = cal.fit_thresholds(normals, 0.90)
    assert spec >= 0.90
    assert np.all(t >= cal.FLOOR) and np.all(t <= cal.CEILING)
    assert t[2] > 0.5                          # the noisy finding gets a stricter threshold
    assert np.allclose(np.delete(t, 2), 0.5)   # quiet findings keep the model's own 0.5
    # q is the smallest that works: one step lower misses the target
    t_lower = np.clip(np.quantile(normals, q - 0.0005, axis=0), cal.FLOOR, cal.CEILING)
    assert np.mean(np.all(normals < t_lower, axis=1)) < 0.90


def test_stricter_target_never_lowers_thresholds():
    normals = _normals()
    t90, _, _ = cal.fit_thresholds(normals, 0.90)
    t98, _, _ = cal.fit_thresholds(normals, 0.98)
    assert np.all(t98 >= t90)


def test_main_writes_a_calibration_the_vision_agent_accepts(tmp_path):
    (tmp_path / "images").mkdir()
    rows = [(f"images/n{i}.png", 0) for i in range(60)] + [(f"images/a{i}.png", 1) for i in range(20)]
    with open(tmp_path / "labels.csv", "w", newline="") as f:
        csv.writer(f).writerows([("image", "abnormal"), *rows])
    scores = np.vstack([_normals(60), np.full((20, 14), 0.9)])

    fake_model = MagicMock(version=vision.XRV_VERSION)
    fake_model.eval.return_value = fake_model
    out = tmp_path / "vision_calibration.json"
    with patch.object(vision, "XRVChestModel", return_value=fake_model), \
         patch.object(vision, "score_images", return_value=scores):
        assert cal.main(["--labels", str(tmp_path / "labels.csv"), "--dataset-name", "Fake",
                         "--target-specificity", "0.9", "--out", str(out)]) == 0

    record = json.loads(out.read_text())
    assert record["model"] == vision.XRV_VERSION
    assert record["calibration_set_results"]["after"]["specificity_any_finding"] >= 0.9
    assert record["calibration_set_results"]["after"]["sensitivity_any_finding"] == 1.0
    assert vision.load_calibration(vision.XRV_VERSION, out) is not None


def test_main_refuses_too_few_normals(tmp_path):
    with open(tmp_path / "labels.csv", "w", newline="") as f:
        csv.writer(f).writerows([("image", "abnormal"), *[(f"n{i}.png", 0) for i in range(10)]])
    assert cal.main(["--labels", str(tmp_path / "labels.csv"), "--out", str(tmp_path / "x.json")]) == 1
