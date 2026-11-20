"""
tests/unit/test_evaluate.py

scripts/evaluate_vision.py: label parsing, metrics, and the end-to-end report.
The model is replaced with fixed scores.
"""
import csv
import importlib.util
import json
import math
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "evaluate_vision.py"
spec = importlib.util.spec_from_file_location("evaluate_vision", SCRIPT)
ev = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ev)


def test_detect_format():
    assert ev.detect_format(["Image Index", "Finding Labels", "Patient ID"]) == "nih"
    assert ev.detect_format(["image", "abnormal"]) == "abnormal"
    assert ev.detect_format(["Path", "Cardiomegaly", "Pleural Effusion"]) == "wide"
    with pytest.raises(ValueError):
        ev.detect_format(["foo", "bar"])


def test_parse_nih_labels():
    rows = [{"Image Index": "a.png", "Finding Labels": "Effusion|Mass"},
            {"Image Index": "b.png", "Finding Labels": "No Finding"}]
    paths, t = ev.parse_labels(rows, "nih")
    assert paths == ["a.png", "b.png"]
    assert list(t["Effusion"]) == [1, 0] and list(t["Mass"]) == [1, 0] and list(t["Edema"]) == [0, 0]
    assert list(t[ev.ANY_FINDING]) == [1, 0]


def test_parse_wide_labels_excludes_uncertain_and_blank():
    rows = [{"Path": "a.png", "Pleural Effusion": "1", "Cardiomegaly": "-1", "Sex": "M"},
            {"Path": "b.png", "Pleural Effusion": "0", "Cardiomegaly": "", "Sex": "F"}]
    _, t = ev.parse_labels(rows, "wide")
    assert set(t) == {"Effusion", "Cardiomegaly"}
    assert list(t["Effusion"]) == [1, 0]
    assert all(math.isnan(v) for v in t["Cardiomegaly"])


def test_compute_metrics():
    y = np.array([0, 0, 1, 1, np.nan])
    s = np.array([0.1, 0.6, 0.7, 0.9, 0.99])
    m = ev.compute_metrics(y, s, threshold=0.5, bootstrap=200)
    assert m["n"] == 4 and m["positives"] == 2           # nan row excluded
    assert m["auc"] == 1.0
    assert m["sensitivity"] == 1.0 and m["specificity"] == 0.5
    lo, hi = m["auc_ci95"]
    assert 0.0 <= lo <= hi <= 1.0


def test_compute_metrics_single_class_has_no_auc():
    m = ev.compute_metrics(np.array([0, 0, 0]), np.array([0.1, 0.2, 0.3]))
    assert m["auc"] is None and m["positives"] == 0


def test_main_writes_report(tmp_path):
    (tmp_path / "images").mkdir()
    rows = [("images/n1.png", 0), ("images/n2.png", 0), ("images/a1.png", 1), ("images/a2.png", 1)]
    for name, _ in rows:
        (tmp_path / name).write_bytes(b"")
    with open(tmp_path / "labels.csv", "w", newline="") as f:
        csv.writer(f).writerows([("image", "abnormal"), *rows])

    scores = np.zeros((4, 14))
    scores[2, 3] = scores[3, 5] = 0.9  # abnormal images have one high finding
    with patch.object(ev, "load_eval_model", return_value=MagicMock(version="fake-model")), \
         patch.object(ev, "predict", return_value=scores):
        assert ev.main(["--labels", str(tmp_path / "labels.csv"), "--bootstrap", "50"]) == 0

    out = json.loads((tmp_path / "eval" / "metrics.json").read_text())
    any_finding = out["results"][ev.ANY_FINDING]
    assert any_finding["auc"] == 1.0 and any_finding["n"] == 4
    assert "AUC" in (tmp_path / "eval" / "metrics.md").read_text()
    assert len((tmp_path / "eval" / "predictions.csv").read_text().splitlines()) == 5


def test_main_reports_missing_images(tmp_path):
    with open(tmp_path / "labels.csv", "w", newline="") as f:
        csv.writer(f).writerows([("image", "abnormal"), ("images/missing.png", 1)])
    assert ev.main(["--labels", str(tmp_path / "labels.csv")]) == 1
