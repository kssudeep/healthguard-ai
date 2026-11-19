"""
agents/validation_agent/agent.py
Pre-pipeline input validation — checks image and symptom text
before the 5-agent pipeline starts.
"""
import logging
import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)

MIN_TEXT_LENGTH = 10
CLINICAL_KEYWORDS = [
    "pain", "cough", "fever", "breath", "chest", "shortness",
    "symptom", "history", "week", "day", "month", "old", "male",
    "female", "presenting", "complain", "reported", "denied",
    "nausea", "fatigue", "swelling", "discharge", "medication",
    "headache", "dizziness", "vomit", "diarrhea", "weight",
]

def validate_image(image: Image.Image) -> tuple:
    """Check if image looks like a chest X-ray."""
    # Check 1: Color variance — X-rays are grayscale, photos are colorful
    if image.mode == "RGB":
        rgb = np.array(image)
        r, g, b = rgb[:,:,0], rgb[:,:,1], rgb[:,:,2]
        color_variance = float(
            np.mean(np.abs(r.astype(int) - g.astype(int))) +
            np.mean(np.abs(g.astype(int) - b.astype(int)))
        )
        if color_variance > 25:
            return False, (
                f"Image appears to be a color photograph "
                f"(color variance: {color_variance:.1f}). "
                f"Please upload a chest X-ray image."
            )

    # Check 2: Aspect ratio — chest X-rays are roughly square or portrait
    w, h = image.size
    aspect = w / h
    if aspect > 2.5 or aspect < 0.4:
        return False, (
            f"Image aspect ratio ({aspect:.2f}) is unusual for a chest X-ray. "
            f"Please upload a standard chest radiograph."
        )

    # Check 3: Intensity — X-rays are mostly dark with bright structures
    gray = np.array(image.convert("L"))
    mean_intensity = float(np.mean(gray))
    if mean_intensity > 210:
        return False, (
            "Image appears too bright to be a chest X-ray. "
            "Please upload a proper chest radiograph."
        )

    # Check 4: Combined check — high intensity + moderate color = likely a photo
    gray = np.array(image.convert("L"))
    mean_intensity = float(np.mean(gray))
    if image.mode == "RGB":
        rgb = np.array(image)
        r, g, b = rgb[:,:,0], rgb[:,:,1], rgb[:,:,2]
        color_var = float(np.mean(np.abs(r.astype(int) - g.astype(int))) +
                         np.mean(np.abs(g.astype(int) - b.astype(int))))
        if mean_intensity > 140 and color_var > 15:
            return False, (
                f"Image appears to be a regular photograph "
                f"(brightness: {mean_intensity:.0f}, color variance: {color_var:.1f}). "
                f"Please upload a chest X-ray image."
            )

    return True, "Image validation passed"


def validate_symptoms(text: str) -> tuple:
    """Check if symptom text has minimum clinical content."""
    if not text or len(text.strip()) < MIN_TEXT_LENGTH:
        return False, (
            f"Symptom description too short (minimum {MIN_TEXT_LENGTH} characters). "
            f"Please describe the patient's symptoms."
        )

    text_lower = text.lower()
    matches = [kw for kw in CLINICAL_KEYWORDS if kw in text_lower]

    if len(matches) == 0:
        return False, (
            "Symptom text does not appear to contain clinical information. "
            "Please describe the patient's symptoms "
            "(e.g., cough, fever, chest pain, shortness of breath)."
        )

    return True, f"Symptom validation passed ({len(matches)} clinical terms found)"


def run_validation_agent(image: Image.Image, symptoms: str) -> tuple:
    """
    Run all validations before pipeline starts.
    Returns (is_valid: bool, message: str)
    """
    img_valid, img_msg = validate_image(image)
    if not img_valid:
        logger.warning(f"[ValidationAgent] Image rejected: {img_msg}")
        return False, img_msg

    text_valid, text_msg = validate_symptoms(symptoms)
    if not text_valid:
        logger.warning(f"[ValidationAgent] Symptoms rejected: {text_msg}")
        return False, text_msg

    logger.info("[ValidationAgent] All inputs valid — proceeding to pipeline")
    return True, "Validation passed"
