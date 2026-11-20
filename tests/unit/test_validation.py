"""
tests/unit/test_validation.py

Input validation: pixel checks, the CLIP chest X-ray detector, and symptom text.
CLIP and the NER model are faked; the real-CLIP tests run only where its weights
are cached (e.g. inside the Docker image).
"""
import glob
import os
from unittest.mock import patch

import numpy as np
import pytest
from PIL import Image, ImageDraw

from agents.nlp_agent import agent as nlp
from agents.validation_agent import agent as val

CLIP_CACHED = bool(glob.glob(os.path.expanduser("~/.cache/huggingface/hub/models--openai--clip-vit-base-patch32/snapshots/*")))
needs_clip = pytest.mark.skipif(not CLIP_CACHED, reason="CLIP weights not cached")


@pytest.fixture(autouse=True)
def no_ner_model():
    with patch.object(nlp, "get_ner_pipeline", return_value=lambda text: []):
        yield


def _grey(value=90, size=(512, 512)):
    return Image.new("RGB", size, (value, value, value))


def _dark_screenshot(w=2186, h=1468):
    im = Image.new("RGB", (w, h), (30, 30, 32))
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, w, 50], fill=(55, 55, 60))
    d.rectangle([0, 50, 300, h], fill=(40, 40, 44))
    for y in range(90, h - 40, 30):
        d.text((330, y), "def run_pipeline(image_path, symptom_text): return graph.invoke(state)", fill=(200, 200, 200))
    return im


# ── Image ─────────────────────────────────────────────────────────────────────

def test_colour_photo_is_rejected_before_the_detector_runs():
    photo = Image.new("RGB", (512, 512), (220, 30, 160))
    with patch.object(val, "chest_xray_probability") as detector:
        ok, msg = val.validate_image(photo)
    assert not ok and "photograph" in msg
    detector.assert_not_called()


def test_detector_rejects_non_xray_with_a_helpful_message():
    with patch.object(val, "chest_xray_probability", return_value=(0.01, "a screenshot")):
        ok, msg = val.validate_image(_dark_screenshot())
    assert not ok
    assert "a screenshot" in msg and "chest X-ray" in msg


def test_detector_accepts_likely_xray():
    with patch.object(val, "chest_xray_probability", return_value=(0.998, "a photograph")):
        assert val.validate_image(_grey())[0]


def test_detector_failure_propagates_so_the_api_can_fail_closed():
    with patch.object(val, "chest_xray_probability", side_effect=OSError("no weights")):
        with pytest.raises(OSError):
            val.run_validation_agent(_grey(), "cough and fever for 3 days")


@needs_clip
@pytest.mark.parametrize("name,image", [
    ("dark-mode screenshot", _dark_screenshot()),
    ("terminal", Image.new("RGB", (1440, 900), (0, 0, 0))),
    ("random noise", Image.fromarray(np.random.default_rng(0).integers(0, 255, (512, 512), dtype=np.uint8)).convert("RGB")),
])
def test_real_detector_rejects_non_xrays(name, image):
    p, _ = val.chest_xray_probability(image)
    assert p < 0.5, f"{name}: P(chest X-ray) = {p:.3f}"


# ── Symptom text ──────────────────────────────────────────────────────────────

@pytest.mark.parametrize("text,valid,n_warnings", [
    ("i have fever", True, 1),                                       # accepted, but asks for detail
    ("Dry cough and fever for 3 days", True, 0),
    ("Sudden sharp chest pain this morning", True, 0),
    ("Routine pre-employment screening, no symptoms.", True, 0),
    ("Denies cough and fever.", True, 1),                           # only absent symptoms
    ("Rule out pneumonia", True, 0),                                # a condition is a reason on its own
    ("Patient feels unwell", True, 1),
    ("Lump in my neck for a month", True, 0),
    ("Sneezing and runny nose", True, 0),
    ("Patient has anosmia for a week", True, 0),
    ("I am hungry today and want pizza", False, 0),                 # "day" used to count as clinical
    ("The weather is nice, how old is the moon", False, 0),         # "old" used to count as clinical
    ("My car is making a noise", False, 0),
    ("I am sad and stressed about exams", False, 0),
    ("short", False, 0),
])
def test_validate_symptoms(text, valid, n_warnings):
    r = val.validate_symptoms(text)
    assert r.is_valid is valid, r.message
    assert len(r.warnings) == n_warnings, r.warnings


def test_single_symptom_warning_names_the_symptom():
    r = val.validate_symptoms("i have fever")
    assert "fever" in r.warnings[0] and "how long" in r.warnings[0]


def test_ner_only_symptoms_do_not_pass_the_gate():
    # The real NER model tags "making a noise" (and "hungry", "sad") as Sign_symptom at ~0.99.
    text = "My car is making a noise"
    fake = lambda t: [{"entity_group": "Sign_symptom", "word": "making a noise", "start": 10, "end": 24, "score": 1.0}]  # noqa: E731
    with patch.object(nlp, "get_ner_pipeline", return_value=fake):
        assert not val.validate_symptoms(text).is_valid


def test_warnings_are_passed_through_run_validation_agent():
    with patch.object(val, "chest_xray_probability", return_value=(0.99, "a photograph")):
        r = val.run_validation_agent(_grey(), "i have fever")
    assert r.is_valid and r.warnings
