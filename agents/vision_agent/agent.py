"""
agents/vision_agent/agent.py

Vision Agent for HealthGuard AI.
- Model: our own fine-tuned DenseNet-121 if VISION_MODEL_WEIGHTS_PATH exists,
  otherwise TorchXRayVision's pretrained chest X-ray DenseNet-121
  (densenet121-res224-all). Never a randomly initialised head.
- 14 NIH ChestX-ray14 pathologies
- Supports DICOM (.dcm) and standard image formats (PNG, JPEG)
- Generates Grad-CAM heatmaps for explainability
- Assesses image quality before inference
- Logs all metrics to MLflow
"""

from __future__ import annotations
import json
import time
import logging
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as T
from PIL import Image

# Grad-CAM via torchcam
from torchcam.methods import GradCAM
from torchcam.utils import overlay_mask

# DICOM support
try:
    import pydicom
    DICOM_AVAILABLE = True
except ImportError:
    DICOM_AVAILABLE = False

from core.state.clinical_state import ClinicalState, VisionFindings
from monitoring.mlflow_tracking.tracker import MLflowTracker
from config.settings import settings

logger = logging.getLogger(__name__)

# ── 14 NIH ChestX-ray14 pathology classes ────────────────────────────────────
PATHOLOGY_CLASSES = [
    "Atelectasis", "Cardiomegaly", "Effusion", "Infiltration",
    "Mass", "Nodule", "Pneumonia", "Pneumothorax",
    "Consolidation", "Edema", "Emphysema", "Fibrosis",
    "Pleural_Thickening", "Hernia",
]

# ── Image preprocessing ────────────────────────────────────────────────────────
TRANSFORM = T.Compose([
    T.Resize(256),
    T.CenterCrop(224),
    T.ToTensor(),
    T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


XRV_WEIGHTS = "densenet121-res224-all"
XRV_VERSION = f"torchxrayvision/{XRV_WEIGHTS}"

# Per-finding detection thresholds fitted by scripts/calibrate_vision.py.
CALIBRATION_PATH = Path(__file__).resolve().parents[2] / "config" / "vision_calibration.json"


def load_calibration(model_version: str, path: Path | None = None) -> dict | None:
    """The calibration record for this model version, or None if absent/unusable."""
    path = path or CALIBRATION_PATH
    if not path.exists():
        return None
    data = json.loads(path.read_text())
    if data.get("model") != model_version:
        logger.warning(f"[VisionAgent] Calibration in {path} is for {data.get('model')}, not {model_version}; ignoring")
        return None
    missing = [c for c in PATHOLOGY_CLASSES if c not in data.get("thresholds", {})]
    if missing:
        logger.warning(f"[VisionAgent] Calibration in {path} lacks thresholds for {missing}; ignoring")
        return None
    return data


def rescale_to_thresholds(scores: torch.Tensor, thresholds: torch.Tensor) -> torch.Tensor:
    """Piecewise-linear map that puts each finding's threshold at 0.5.

    Same idea as TorchXRayVision's op_norm: [0, t] → [0, 0.5] and [t, 1] → [0.5, 1],
    so "score ≥ 0.5 means detected" holds after recalibration too.
    """
    below = scores / thresholds * 0.5
    above = 0.5 + (scores - thresholds) / (1 - thresholds) * 0.5
    return torch.where(scores < thresholds, below, above).clamp(0.0, 1.0)


class ChestXRayModel(nn.Module):
    """
    DenseNet-121 modified for multi-label classification (14 pathologies).
    Based on the CheXNet architecture (Rajpurkar et al., 2017).
    Final sigmoid instead of softmax — each pathology is independent.

    Only meaningful with weights from ml/vision/train.py: the classifier head
    is randomly initialised until a checkpoint is loaded.
    """

    version = "healthguard-densenet121"

    def __init__(self, num_classes: int = 14, pretrained: bool = True):
        super().__init__()
        densenet = models.densenet121(
            weights=models.DenseNet121_Weights.IMAGENET1K_V1 if pretrained else None
        )
        # Replace classifier head
        in_features = densenet.classifier.in_features
        densenet.classifier = nn.Sequential(
            nn.Linear(in_features, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, num_classes),
            nn.Sigmoid(),
        )
        self.model = densenet

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)

    def get_features_layer(self):
        """Returns the final conv layer for GradCAM."""
        return self.model.features.denseblock4

    def preprocess(self, img: Image.Image) -> torch.Tensor:
        """PIL RGB image → normalised 3×224×224 tensor (ImageNet statistics)."""
        return TRANSFORM(img)


class XRVChestModel(nn.Module):
    """
    TorchXRayVision DenseNet-121 trained on chest X-rays, outputs reordered to
    PATHOLOGY_CLASSES.

    Scores are calibrated per pathology so that 0.5 is the model's operating
    threshold (TorchXRayVision's op_norm) — read ≥ 0.5 as "detected", not as a
    50% probability.

    Research/demo use only: trained on NIH, PadChest, CheXpert, MIMIC-CXR, Google
    NIH relabels, OpenI and RSNA, several of which forbid commercial use. A
    product needs its own weights trained on commercially licensed data.

    With calibrated=True (default) and a matching config/vision_calibration.json,
    scores are rescaled so the calibrated per-finding thresholds sit at 0.5.
    The model's built-in thresholds flag almost every normal X-ray (Montgomery:
    specificity 1%), so the calibration is what makes "detected" meaningful.
    """

    def __init__(self, weights: str = XRV_WEIGHTS, calibrated: bool = True):
        super().__init__()
        # Lazy: heavy import, and tests mock the model. Importing torchxrayvision
        # adds its baseline_models folders (one has a `config` module) to
        # sys.path, so config.settings must already be imported — it is, at the
        # top of this module. Don't import torchxrayvision at module level.
        import torchxrayvision as xrv

        self._xrv = xrv
        self.model = xrv.models.DenseNet(weights=weights)
        self.version = f"torchxrayvision/{weights}"
        missing = [c for c in PATHOLOGY_CLASSES if c not in self.model.pathologies]
        if missing:
            raise RuntimeError(f"TorchXRayVision model {weights} lacks pathologies: {missing}")
        self.register_buffer(
            "class_index",
            torch.tensor([self.model.pathologies.index(c) for c in PATHOLOGY_CLASSES]),
            persistent=False,
        )
        self._crop = xrv.datasets.XRayCenterCrop()
        self._resize = xrv.datasets.XRayResizer(224)

        self.calibration = load_calibration(self.version) if calibrated else None
        thresholds = (
            torch.tensor([self.calibration["thresholds"][c] for c in PATHOLOGY_CLASSES])
            if self.calibration else None
        )
        self.register_buffer("thresholds", thresholds, persistent=False)

    def preprocess(self, img: Image.Image) -> torch.Tensor:
        """PIL image → 1×224×224 tensor scaled to TorchXRayVision's [-1024, 1024] range."""
        arr = self._xrv.datasets.normalize(np.asarray(img.convert("L"), dtype=np.float32), 255)
        arr = self._resize(self._crop(arr[None, ...]))
        return torch.from_numpy(np.ascontiguousarray(arr)).float()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.model(x)[:, self.class_index]
        if self.thresholds is not None:
            out = rescale_to_thresholds(out, self.thresholds)
        return out

    def get_features_layer(self):
        """Final dense block, for GradCAM."""
        return self.model.features.denseblock4


def _calibration_note(calibration: dict | None) -> str:
    if not calibration:
        return "built-in thresholds, uncalibrated"
    return f"thresholds calibrated on {calibration.get('dataset', 'unknown data')}"


def describe_vision_backend() -> str:
    """Human-readable name of the model load_model() will use (without loading it)."""
    weights_path = settings.VISION_MODEL_WEIGHTS_PATH
    if weights_path and Path(weights_path).exists():
        return f"densenet121 fine-tuned ({Path(weights_path).name})"
    note = _calibration_note(load_calibration(XRV_VERSION))
    return f"torchxrayvision {XRV_WEIGHTS} (pretrained chest X-ray model, research use only; {note})"


def describe_model(model: nn.Module) -> str:
    """Description of an already-loaded model, including its calibration state."""
    version = str(getattr(model, "version", type(model).__name__))
    if version.startswith("torchxrayvision/"):
        return f"{version} ({_calibration_note(getattr(model, 'calibration', None))})"
    return version


def load_model(weights_path: str = None, calibrated: bool = True) -> nn.Module:
    """
    Our fine-tuned checkpoint if one exists, otherwise TorchXRayVision's
    pretrained chest X-ray model.

    There is deliberately no ImageNet fallback: with a randomly initialised
    classifier head it returned different "diagnoses" for the same image on
    every restart and labelled a plain grey square as Pneumothorax.
    """
    if weights_path and Path(weights_path).exists():
        model = ChestXRayModel(num_classes=14, pretrained=False)  # checkpoint supplies every weight
        checkpoint = torch.load(weights_path, map_location="cpu")
        model.load_state_dict(checkpoint["model_state_dict"])
        model.version = f"healthguard-densenet121:{Path(weights_path).name}"
        logger.info(f"[VisionAgent] Loaded fine-tuned weights from {weights_path}")
    else:
        model = XRVChestModel(calibrated=calibrated)
        logger.info(f"[VisionAgent] Using {describe_model(model)}")
    model.eval()
    return model


# Singleton model (loaded on first use)
_model: nn.Module = None
_device: torch.device = None


def get_model() -> tuple[nn.Module, torch.device]:
    global _model, _device
    if _model is None:
        _device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        _model = load_model(settings.VISION_MODEL_WEIGHTS_PATH).to(_device)
        logger.info(f"[VisionAgent] Model loaded on {_device}")
    return _model, _device


def score_images(paths: list, model: nn.Module | None = None, batch_size: int = 16,
                 progress: bool = True) -> np.ndarray:
    """(N, 14) finding scores in PATHOLOGY_CLASSES order, exactly as the agent computes them."""
    if model is None:
        model, device = get_model()
    else:
        device = next(model.parameters()).device
    out = []
    with torch.no_grad():
        for i in range(0, len(paths), batch_size):
            batch = torch.stack([model.preprocess(load_image(str(p))[0]) for p in paths[i:i + batch_size]])
            out.append(model(batch.to(device)).cpu().numpy())
            if progress:
                print(f"  scored {min(i + batch_size, len(paths))}/{len(paths)}", flush=True)
    return np.concatenate(out)


# ── DICOM / image loading ─────────────────────────────────────────────────────

def load_image(image_path: str) -> tuple[Image.Image, dict]:
    """
    Loads image from path. Handles:
    - DICOM (.dcm): extracts pixel array + metadata
    - PNG / JPEG: standard PIL loading
    Returns (PIL Image in RGB, metadata dict).
    """
    path = Path(image_path)
    metadata = {"format": path.suffix.lower()}

    if path.suffix.lower() == ".dcm":
        if not DICOM_AVAILABLE:
            raise ImportError("pydicom required for DICOM support: pip install pydicom")
        ds = pydicom.dcmread(str(path))
        pixel_array = ds.pixel_array.astype(np.float32)
        # Normalize to 0-255
        pixel_array = (pixel_array - pixel_array.min()) / (pixel_array.max() - pixel_array.min() + 1e-8)
        pixel_array = (pixel_array * 255).astype(np.uint8)
        img = Image.fromarray(pixel_array).convert("RGB")
        metadata.update({
            "PatientID": str(getattr(ds, "PatientID", "unknown")),
            "StudyDate": str(getattr(ds, "StudyDate", "unknown")),
            "Modality": str(getattr(ds, "Modality", "unknown")),
            "ViewPosition": str(getattr(ds, "ViewPosition", "unknown")),
        })
    else:
        img = Image.open(path).convert("RGB")

    return img, metadata


def assess_image_quality(img: Image.Image) -> float:
    """
    Heuristic image quality score (0–1).
    Checks: resolution, contrast, brightness distribution.
    """
    arr = np.array(img.convert("L"), dtype=np.float32)
    # Contrast (std of pixel values)
    contrast = arr.std() / 128.0
    # Brightness (avoid over/under exposed)
    mean_brightness = arr.mean() / 255.0
    brightness_score = 1.0 - abs(mean_brightness - 0.5) * 2
    # Resolution
    w, h = img.size
    resolution_score = min(1.0, (w * h) / (512 * 512))
    quality = (contrast * 0.4 + brightness_score * 0.4 + resolution_score * 0.2)
    return float(np.clip(quality, 0.0, 1.0))


# ── Grad-CAM generation ───────────────────────────────────────────────────────

def generate_gradcam(
    model: nn.Module,
    tensor: torch.Tensor,
    target_class_idx: int,
    output_path: str,
    original_img: Image.Image,
) -> str:
    """
    Generates and saves a Grad-CAM heatmap overlay.
    Returns the saved path.
    """
    try:
        cam_extractor = GradCAM(model, target_layer=model.get_features_layer())
        with torch.enable_grad():
            out = model(tensor.unsqueeze(0))
            activation_map = cam_extractor(target_class_idx, out)

        # Overlay on original image
        result = overlay_mask(
            original_img,
            Image.fromarray(activation_map[0].squeeze().numpy()),
            alpha=0.5,
        )
        result.save(output_path)
        logger.info(f"[VisionAgent] GradCAM saved to {output_path}")
        return output_path
    except Exception as e:
        logger.error(f"[VisionAgent] GradCAM failed: {e}")
        return ""


# ── Main agent function ───────────────────────────────────────────────────────

def run_vision_agent(state: ClinicalState) -> ClinicalState:
    """
    LangGraph node: Vision Agent.
    Reads image_path from state, runs inference, writes VisionFindings back.
    """
    start = time.time()
    tracker = MLflowTracker()
    logger.info(f"[VisionAgent] Processing image: {state['image_path']}")

    try:
        # 1. Load image
        img, dicom_meta = load_image(state["image_path"])

        # 2. Quality check
        quality_score = assess_image_quality(img)
        if quality_score < 0.2:
            logger.warning(f"[VisionAgent] Low quality image: {quality_score:.2f}")

        # 3. Preprocess (each model brings its own preprocessing)
        model, device = get_model()
        tensor = model.preprocess(img).to(device)

        # 4. Inference
        # GradCAM requires gradients - no torch.no_grad()
        predictions = model(tensor.unsqueeze(0)).squeeze().cpu().detach().numpy()

        # 5. Build pathology scores dict
        pathology_scores = {
            cls: float(score)
            for cls, score in zip(PATHOLOGY_CLASSES, predictions)
        }
        # Clearly detected (>= threshold + margin) vs borderline (within the margin
        # of the threshold). A score of 0.500 vs 0.498 is a coin flip, so borderline
        # findings are never reported as present.
        from agents.orchestrator.imaging_check import BORDERLINE, DETECTED, score_status

        significant = {k: v for k, v in pathology_scores.items() if score_status(v) == DETECTED}
        borderline = {k: v for k, v in pathology_scores.items() if score_status(v) == BORDERLINE}
        top_finding = max(pathology_scores, key=pathology_scores.get)
        top_confidence = pathology_scores[top_finding]

        # 6. Generate Grad-CAM for top finding
        top_idx = PATHOLOGY_CLASSES.index(top_finding)
        gradcam_path = os.path.join(
            settings.GRADCAM_OUTPUT_DIR,
            f"{state['session_id']}_gradcam.png",
        )
        os.makedirs(settings.GRADCAM_OUTPUT_DIR, exist_ok=True)
        gradcam_path = generate_gradcam(
            model, tensor, top_idx, gradcam_path, img
        )

        elapsed = (time.time() - start) * 1000

        # 7. Build findings object
        findings = VisionFindings(
            pathologies=significant,
            borderline=borderline,
            scores=pathology_scores,
            top_finding=top_finding,
            confidence=top_confidence,
            gradcam_heatmap_path=gradcam_path,
            image_quality_score=quality_score,
            dicom_metadata=dicom_meta,
            model_version=describe_model(model),
            inference_time_ms=elapsed,
        )

        # 8. Log to MLflow
        tracker.log_metrics(state["mlflow_run_id"], {
            "vision_top_confidence": top_confidence,
            "vision_quality_score": quality_score,
            "vision_inference_ms": elapsed,
            "vision_significant_findings": len(significant),
        })

        logger.info(
            f"[VisionAgent] Done. Top finding: {top_finding} "
            f"({top_confidence:.2%}) in {elapsed:.0f}ms"
        )

        return {
            **state,
            "vision_findings": findings,
            "status": "vision_complete",
            "messages": state["messages"] + [{
                "role": "assistant",
                "agent": "vision_agent",
                "content": (
                    f"Vision analysis complete. Highest-scoring finding: {top_finding} "
                    f"(score {top_confidence:.1%}). "
                    f"Detected findings: {', '.join(list(significant.keys())[:3]) or 'none'}. "
                    f"Borderline: {', '.join(list(borderline.keys())[:3]) or 'none'}."
                ),
            }],
        }

    except Exception as e:
        logger.error(f"[VisionAgent] Error: {e}", exc_info=True)
        return {
            **state,
            "error_log": state["error_log"] + [f"VisionAgent: {str(e)}"],
            "status": "failed",
        }
