"""
tests/unit/test_vision.py

Vision model selection and output handling. The real TorchXRayVision tests run
only where its weights are already cached (e.g. inside the Docker image), so CI
never downloads them.
"""
import glob
import importlib.util
import json
import os
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch
from PIL import Image

from agents.vision_agent import agent as vision
from config.settings import settings

XRV_WEIGHTS_CACHED = bool(
    importlib.util.find_spec("torchxrayvision")
    and glob.glob(os.path.expanduser("~/.torchxrayvision/models_data/*densenet121*best.pt"))
)
needs_xrv = pytest.mark.skipif(not XRV_WEIGHTS_CACHED, reason="TorchXRayVision weights not cached")


# ── Model selection ───────────────────────────────────────────────────────────

def test_without_finetuned_weights_uses_pretrained_xray_model(tmp_path):
    stub = MagicMock(name="XRVChestModel instance")
    with patch.object(vision, "XRVChestModel", return_value=stub) as xrv_cls, \
         patch.object(vision, "ChestXRayModel") as imagenet_cls:
        model = vision.load_model(str(tmp_path / "missing.pth"))
    assert model is stub
    xrv_cls.assert_called_once()
    imagenet_cls.assert_not_called()  # the random-head ImageNet fallback is gone


def test_finetuned_checkpoint_is_loaded_when_present(tmp_path):
    reference = vision.ChestXRayModel(num_classes=14, pretrained=False)
    path = tmp_path / "best.pth"
    torch.save({"model_state_dict": reference.state_dict()}, path)
    with patch.object(vision, "XRVChestModel") as xrv_cls:
        model = vision.load_model(str(path))
    xrv_cls.assert_not_called()
    assert isinstance(model, vision.ChestXRayModel)
    assert model.version.endswith("best.pth")
    x = torch.zeros(1, 3, 224, 224)
    reference.eval()
    assert torch.allclose(model(x), reference(x))


def test_describe_vision_backend(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "VISION_MODEL_WEIGHTS_PATH", str(tmp_path / "missing.pth"))
    assert "torchxrayvision" in vision.describe_vision_backend()


# ── Agent output ──────────────────────────────────────────────────────────────

def _run_agent(tmp_path, scores):
    model = MagicMock()
    model.preprocess.return_value = torch.zeros(1, 224, 224)
    model.return_value = torch.tensor([scores])
    model.version = "fake-model"
    img_path = tmp_path / "x.png"
    Image.fromarray(np.full((256, 256), 100, dtype=np.uint8)).save(img_path)
    state = {"session_id": "t", "image_path": str(img_path), "mlflow_run_id": "r", "messages": [], "error_log": []}
    with patch.object(vision, "get_model", return_value=(model, torch.device("cpu"))), \
         patch.object(vision, "MLflowTracker", MagicMock()), \
         patch.object(vision, "generate_gradcam", return_value=""), \
         patch.object(settings, "GRADCAM_OUTPUT_DIR", str(tmp_path)):
        return vision.run_vision_agent(state), model


def test_detected_and_borderline_findings_are_separated(tmp_path):
    scores = [0.0] * 14
    scores[vision.PATHOLOGY_CLASSES.index("Effusion")] = 0.81
    scores[vision.PATHOLOGY_CLASSES.index("Cardiomegaly")] = 0.50   # on the threshold: borderline
    scores[vision.PATHOLOGY_CLASSES.index("Mass")] = 0.49           # just under: borderline
    out, model = _run_agent(tmp_path, scores)
    f = out["vision_findings"]
    assert set(f.pathologies) == {"Effusion"}
    assert set(f.borderline) == {"Cardiomegaly", "Mass"}
    assert len(f.scores) == 14 and f.scores["Effusion"] == pytest.approx(0.81)
    assert f.top_finding == "Effusion"
    assert f.model_version == "fake-model"
    model.preprocess.assert_called_once()   # model-specific preprocessing is used


def test_nothing_detected_is_reported_as_none(tmp_path):
    out, _ = _run_agent(tmp_path, [0.2] * 13 + [0.3])
    assert out["vision_findings"].pathologies == {}
    assert out["vision_findings"].borderline == {}
    assert "Detected findings: none" in out["messages"][-1]["content"]


def test_fallback_diagnosis_requires_a_clearly_detected_finding():
    from agents.orchestrator.synthesizer import _fallback_diagnosis
    from core.state.clinical_state import VisionFindings

    assert _fallback_diagnosis(VisionFindings(pathologies={"Effusion": 0.8}, top_finding="Effusion")) == "Effusion"
    borderline_only = VisionFindings(borderline={"Effusion": 0.51}, top_finding="Effusion", confidence=0.51)
    assert "No definite abnormality" in _fallback_diagnosis(borderline_only)
    assert _fallback_diagnosis(None) == "Undetermined"


# ── Calibration ───────────────────────────────────────────────────────────────

def test_rescale_puts_each_threshold_at_half():
    t = torch.tensor([0.7, 0.5, 0.9])
    assert torch.allclose(vision.rescale_to_thresholds(t, t), torch.full((3,), 0.5))
    s = torch.tensor([0.35, 0.75, 0.0])
    assert torch.allclose(vision.rescale_to_thresholds(s, t), torch.tensor([0.25, 0.75, 0.0]))
    grid = torch.linspace(0, 1, 101)
    out = vision.rescale_to_thresholds(grid, torch.full((101,), 0.8))
    assert torch.all(out[1:] >= out[:-1]) and out[0] == 0 and out[-1] == 1   # monotonic, endpoints fixed


def _write_calibration(path, model=vision.XRV_VERSION, thresholds=None):
    thresholds = thresholds if thresholds is not None else {c: 0.6 for c in vision.PATHOLOGY_CLASSES}
    path.write_text(json.dumps({"model": model, "dataset": "Test set", "thresholds": thresholds}))
    return path


def test_load_calibration(tmp_path):
    assert vision.load_calibration(vision.XRV_VERSION, tmp_path / "none.json") is None
    good = _write_calibration(tmp_path / "good.json")
    assert vision.load_calibration(vision.XRV_VERSION, good)["thresholds"]["Effusion"] == 0.6
    other_model = _write_calibration(tmp_path / "other.json", model="some/other-model")
    assert vision.load_calibration(vision.XRV_VERSION, other_model) is None
    partial = _write_calibration(tmp_path / "partial.json", thresholds={"Effusion": 0.6})
    assert vision.load_calibration(vision.XRV_VERSION, partial) is None


# ── Real TorchXRayVision model ────────────────────────────────────────────────

@pytest.fixture(scope="module")
def xrv_model():
    # Uncalibrated, so outputs can be compared with the raw TorchXRayVision model
    # regardless of what config/vision_calibration.json contains.
    return vision.XRVChestModel(calibrated=False)


def _xray_like():
    yy, xx = np.mgrid[0:512, 0:512]
    lungs = (((xx - 170) / 90) ** 2 + ((yy - 260) / 170) ** 2 < 1) | (((xx - 342) / 90) ** 2 + ((yy - 260) / 170) ** 2 < 1)
    return Image.fromarray(np.where(lungs, 40, 175).astype(np.uint8), "L").convert("RGB")


@needs_xrv
def test_xrv_outputs_follow_pathology_class_order(xrv_model):
    x = xrv_model.preprocess(_xray_like()).unsqueeze(0)
    assert x.shape == (1, 1, 224, 224)
    with torch.no_grad():
        ours, raw = xrv_model(x)[0], xrv_model.model(x)[0]
    for i, cls in enumerate(vision.PATHOLOGY_CLASSES):
        assert ours[i] == raw[xrv_model.model.pathologies.index(cls)], cls


@needs_xrv
def test_xrv_is_deterministic_across_instances(xrv_model):
    x = xrv_model.preprocess(_xray_like()).unsqueeze(0)
    with torch.no_grad():
        a = xrv_model(x)
        b = vision.XRVChestModel(calibrated=False).eval()(x)
    assert torch.equal(a, b)  # the old random head gave different "diagnoses" on every restart


@needs_xrv
def test_xrv_calibration_is_applied(tmp_path, monkeypatch):
    x = vision.XRVChestModel(calibrated=False).eval()
    inp = x.preprocess(_xray_like()).unsqueeze(0)
    with torch.no_grad():
        raw = x(inp)
    # thresholds of 0.5 everywhere must leave scores unchanged
    monkeypatch.setattr(vision, "CALIBRATION_PATH", _write_calibration(
        tmp_path / "half.json", thresholds={c: 0.5 for c in vision.PATHOLOGY_CLASSES}))
    with torch.no_grad():
        assert torch.allclose(vision.XRVChestModel().eval()(inp), raw, atol=1e-6)
    # real thresholds rescale every finding as rescale_to_thresholds says
    monkeypatch.setattr(vision, "CALIBRATION_PATH", _write_calibration(tmp_path / "c.json"))
    cal = vision.XRVChestModel().eval()
    assert "calibrated on Test set" in vision.describe_model(cal)
    with torch.no_grad():
        assert torch.allclose(cal(inp), vision.rescale_to_thresholds(raw, torch.full((14,), 0.6)), atol=1e-6)


@needs_xrv
def test_xrv_gradcam_produces_a_heatmap(xrv_model, tmp_path):
    img = _xray_like()
    out = vision.generate_gradcam(xrv_model, xrv_model.preprocess(img), 0, str(tmp_path / "cam.png"), img)
    assert out and os.path.getsize(out) > 0
