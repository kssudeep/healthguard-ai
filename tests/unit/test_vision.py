"""
tests/unit/test_vision.py

Vision model selection and output handling. The real TorchXRayVision tests run
only where its weights are already cached (e.g. inside the Docker image), so CI
never downloads them.
"""
import glob
import importlib.util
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


def test_only_findings_at_or_above_threshold_are_reported(tmp_path):
    scores = [0.0] * 14
    scores[vision.PATHOLOGY_CLASSES.index("Effusion")] = 0.81
    scores[vision.PATHOLOGY_CLASSES.index("Cardiomegaly")] = 0.50
    scores[vision.PATHOLOGY_CLASSES.index("Mass")] = 0.49
    out, model = _run_agent(tmp_path, scores)
    f = out["vision_findings"]
    assert set(f.pathologies) == {"Effusion", "Cardiomegaly"}
    assert f.top_finding == "Effusion"
    assert f.model_version == "fake-model"
    model.preprocess.assert_called_once()   # model-specific preprocessing is used


def test_nothing_detected_is_reported_as_none(tmp_path):
    out, _ = _run_agent(tmp_path, [0.2] * 13 + [0.3])
    assert out["vision_findings"].pathologies == {}
    assert "Detected findings: none" in out["messages"][-1]["content"]


def test_fallback_diagnosis_requires_a_detected_finding():
    from agents.orchestrator.synthesizer import _fallback_diagnosis
    from core.state.clinical_state import VisionFindings

    assert _fallback_diagnosis(VisionFindings(top_finding="Effusion", confidence=0.8)) == "Effusion"
    assert "No significant finding" in _fallback_diagnosis(VisionFindings(top_finding="Effusion", confidence=0.3))
    assert _fallback_diagnosis(None) == "Undetermined"


# ── Real TorchXRayVision model ────────────────────────────────────────────────

@pytest.fixture(scope="module")
def xrv_model():
    return vision.XRVChestModel()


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
        b = vision.XRVChestModel().eval()(x)
    assert torch.equal(a, b)  # the old random head gave different "diagnoses" on every restart


@needs_xrv
def test_xrv_gradcam_produces_a_heatmap(xrv_model, tmp_path):
    img = _xray_like()
    out = vision.generate_gradcam(xrv_model, xrv_model.preprocess(img), 0, str(tmp_path / "cam.png"), img)
    assert out and os.path.getsize(out) > 0
