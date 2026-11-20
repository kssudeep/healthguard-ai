"""
agents/validation_agent/agent.py

Pre-pipeline input validation — runs before any model or LLM call.

Image
  1. Cheap pixel checks: colour photographs, extreme aspect ratios, blank-bright
     images.
  2. A CLIP zero-shot check: "is this a chest X-ray, or a screenshot / photo /
     document / another kind of scan?". The pixel checks alone accepted any dark
     image, including dark-mode screenshots.
     Measured (scripts/evaluate_xray_detector.py): all 800 Montgomery + Shenzhen
     chest X-rays scored P(chest X-ray) >= 0.997; screenshots and photos <= 0.05.

Symptom text
  Must contain at least one symptom from the NLP agent's curated chest-focused
  lexicon (affirmed or negated), a chest condition being investigated ("r/o
  pneumonia", "known TB"), or an explicit "no symptoms / routine screening".
  The NER model is deliberately NOT used here: it labels "hungry", "sad" and
  "my car is making a noise" as symptoms with ~0.99 confidence.
  Valid but thin text, e.g. a single symptom with no duration, is accepted with
  a warning rather than rejected — "fever" alone is a normal reason to order a
  chest X-ray.
"""
from __future__ import annotations

import logging
import re
import threading
from dataclasses import dataclass, field

import numpy as np
from PIL import Image

from config.settings import settings

logger = logging.getLogger(__name__)

MIN_TEXT_LENGTH = 10


@dataclass
class ValidationResult:
    is_valid: bool
    message: str
    warnings: list[str] = field(default_factory=list)


# ── Image: pixel checks ───────────────────────────────────────────────────────

def _colour_variance(rgb: np.ndarray) -> float:
    r, g, b = (rgb[..., i].astype(int) for i in range(3))
    return float(np.mean(np.abs(r - g)) + np.mean(np.abs(g - b)))


def check_pixels(image: Image.Image) -> tuple[bool, str]:
    """Fast heuristics that reject obvious non-radiographs without running a model."""
    rgb = np.asarray(image.convert("RGB"))
    colour_var = _colour_variance(rgb)
    brightness = float(np.asarray(image.convert("L")).mean())

    if colour_var > 25:
        return False, (f"Image appears to be a color photograph (color variance: {colour_var:.1f}). "
                       "Please upload a chest X-ray image.")
    w, h = image.size
    if not 0.4 <= w / h <= 2.5:
        return False, (f"Image aspect ratio ({w / h:.2f}) is unusual for a chest X-ray. "
                       "Please upload a standard chest radiograph.")
    if brightness > 210:
        return False, "Image appears too bright to be a chest X-ray. Please upload a proper chest radiograph."
    if brightness > 140 and colour_var > 15:
        return False, (f"Image appears to be a regular photograph (brightness: {brightness:.0f}, "
                       f"color variance: {colour_var:.1f}). Please upload a chest X-ray image.")
    return True, "Pixel checks passed"


# ── Image: CLIP zero-shot chest X-ray detector ────────────────────────────────

XRAY_DETECTOR_MODEL = "openai/clip-vit-base-patch32"
CHEST_XRAY_PROMPTS = ["a chest x-ray", "a frontal chest radiograph"]
# prompt → how we describe it to the user
OTHER_PROMPTS = {
    "a screenshot of a computer screen": "a screenshot",
    "a screenshot of a phone app": "a screenshot",
    "a photo": "a photograph",
    "a document with text": "a document",
    "a drawing or illustration": "a drawing or illustration",
    "an x-ray of a hand": "an X-ray of another body part",
    "an x-ray of a knee or leg": "an X-ray of another body part",
    "a dental x-ray": "a dental X-ray",
    "a CT scan": "a CT scan",
    "an MRI scan": "an MRI scan",
    "an ultrasound image": "an ultrasound image",
    "a microscope image": "a microscope image",
    "a blank or noisy image": "a blank or noisy image",
}
_PROMPTS = CHEST_XRAY_PROMPTS + list(OTHER_PROMPTS)

_clip = None
_clip_lock = threading.Lock()


def _get_clip():
    global _clip
    with _clip_lock:
        if _clip is None:
            from transformers import CLIPModel, CLIPProcessor

            logger.info(f"[ValidationAgent] Loading X-ray detector {XRAY_DETECTOR_MODEL}")
            _clip = (CLIPModel.from_pretrained(XRAY_DETECTOR_MODEL).eval(),
                     CLIPProcessor.from_pretrained(XRAY_DETECTOR_MODEL))
    return _clip


def chest_xray_probability(image: Image.Image) -> tuple[float, str]:
    """(P(image is a chest X-ray), what it most looks like otherwise).

    Raises if the detector can't be loaded — callers must fail closed rather
    than let unchecked images through.
    """
    import torch

    model, processor = _get_clip()
    inputs = processor(text=_PROMPTS, images=[image.convert("RGB")], return_tensors="pt", padding=True)
    with torch.no_grad():
        probs = model(**inputs).logits_per_image.softmax(dim=1)[0].numpy()
    p_chest = float(probs[: len(CHEST_XRAY_PROMPTS)].sum())
    best_other = list(OTHER_PROMPTS)[int(np.argmax(probs[len(CHEST_XRAY_PROMPTS):]))]
    return p_chest, OTHER_PROMPTS[best_other]


def validate_image(image: Image.Image) -> tuple[bool, str]:
    """Pixel checks, then the CLIP detector."""
    ok, msg = check_pixels(image)
    if not ok:
        return False, msg
    p_chest, looks_like = chest_xray_probability(image)
    if p_chest < settings.XRAY_DETECTOR_THRESHOLD:
        return False, (f"This doesn't look like a chest X-ray — it looks more like {looks_like} "
                       f"(chest X-ray likelihood {p_chest:.0%}). Please upload a frontal chest radiograph.")
    return True, f"Image validation passed (chest X-ray likelihood {p_chest:.0%})"


# ── Symptom text ──────────────────────────────────────────────────────────────

NO_SYMPTOMS_RE = re.compile(
    r"\b(asymptomatic|no (current |other )?(symptoms|complaints)|symptom[- ]free|"
    r"routine (screening|check[- ]?up|exam(ination)?)|screening|pre[- ]employment|"
    r"pre[- ]?op(erative)?|follow[- ]?up)\b",
    re.IGNORECASE,
)
# Chest conditions that are a reason for the X-ray on their own ("r/o pneumonia").
CONDITION_RE = re.compile(
    r"\b(pneumonia|tuberculosis|tb|covid(-19)?|asthma|copd|bronchitis|bronchiectasis|emphysema|"
    r"lung cancer|lung mass|lung nodule|pulmonary embolism|heart failure|cardiomegaly|"
    r"pleural effusion|effusion|pneumothorax|sarcoidosis|pulmonary fibrosis|interstitial lung disease)\b",
    re.IGNORECASE,
)
DURATION_RE = re.compile(
    r"\b(\d+|a|an|one|two|three|four|five|six|seven|eight|nine|ten|few|several|couple of)\s*"
    r"(hours?|hrs?|days?|weeks?|wks?|months?|years?|yrs?)\b"
    r"|\b(yesterday|today|tonight|overnight|since|last (night|week|month)|this (morning|week)|"
    r"chronic|acute|sudden(ly)?|recent(ly)?)\b",
    re.IGNORECASE,
)


def _recognised_symptoms(text: str) -> tuple[list[str], list[str]]:
    """(affirmed, negated) symptoms from the curated lexicon only (see module docstring)."""
    from agents.nlp_agent.agent import extract_lexicon_symptoms

    ents = extract_lexicon_symptoms(text)
    return list(dict.fromkeys(e.text for e in ents if not e.negated)), [e.text for e in ents if e.negated]


def validate_symptoms(text: str) -> ValidationResult:
    if not text or len(text.strip()) < MIN_TEXT_LENGTH:
        return ValidationResult(False, (f"Symptom description too short (minimum {MIN_TEXT_LENGTH} characters). "
                                        "Please describe the patient's symptoms."))

    affirmed, negated = _recognised_symptoms(text)
    says_no_symptoms = bool(NO_SYMPTOMS_RE.search(text))
    names_condition = bool(CONDITION_RE.search(text))
    if not affirmed and not negated and not says_no_symptoms and not names_condition:
        return ValidationResult(False, (
            "No symptoms relevant to a chest X-ray were recognised in the description. Describe the "
            "patient's symptoms (e.g. \"cough and fever for 3 days\"), the condition being checked "
            "(e.g. \"rule out pneumonia\"), or write \"no symptoms — routine screening\"."))

    warnings = []
    if len(affirmed) == 1 and not DURATION_RE.search(text) and not names_condition:
        warnings.append(
            f"Only one symptom ({affirmed[0]}) and no duration were given. Adding how long it has lasted "
            "and any other symptoms (e.g. \"fever for 3 days with a dry cough\") gives a more useful report.")
    elif not affirmed and negated and not says_no_symptoms and not names_condition:
        warnings.append("Only absent symptoms were described (e.g. \"no fever\"). Add the reason for the X-ray "
                        "or any current symptoms for a more useful report.")
    found = ", ".join(affirmed) or "none current"
    return ValidationResult(True, f"Symptom validation passed (symptoms: {found})", warnings)


# ── Entry point ───────────────────────────────────────────────────────────────

def run_validation_agent(image: Image.Image, symptoms: str) -> ValidationResult:
    """Validates image and symptoms before the pipeline starts.

    Raises if the X-ray detector is unavailable (callers should return 503).
    """
    img_ok, img_msg = validate_image(image)
    if not img_ok:
        logger.warning(f"[ValidationAgent] Image rejected: {img_msg}")
        return ValidationResult(False, img_msg)

    text_result = validate_symptoms(symptoms)
    if not text_result.is_valid:
        logger.warning(f"[ValidationAgent] Symptoms rejected: {text_result.message}")
        return text_result

    logger.info("[ValidationAgent] All inputs valid — proceeding to pipeline")
    return ValidationResult(True, "Validation passed", text_result.warnings)
