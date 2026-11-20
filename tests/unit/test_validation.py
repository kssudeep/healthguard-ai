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

HF = os.path.expanduser("~/.cache/huggingface/hub/")
CLIP_CACHED = bool(glob.glob(HF + "models--openai--clip-vit-base-patch32/snapshots/*"))
needs_clip = pytest.mark.skipif(not CLIP_CACHED, reason="CLIP weights not cached")
GATE_READY = bool(glob.glob(HF + "models--pritamdeka--S-PubMedBert-MS-MARCO/snapshots/*")) and val.SYMPTOM_GATE_PATH.exists()
needs_gate = pytest.mark.skipif(not GATE_READY, reason="embedding model not cached or no trained gate")


@pytest.fixture(autouse=True)
def no_ner_model():
    with patch.object(nlp, "get_ner_pipeline", return_value=lambda text: []):
        yield


@pytest.fixture
def no_trained_gate():
    """Lexicon fallback (what happens without config/symptom_gate.json)."""
    with patch.object(val, "medical_text_probability", return_value=None):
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
def test_lexicon_fallback_gate(no_trained_gate, text, valid, n_warnings):
    r = val.validate_symptoms(text)
    assert r.is_valid is valid, r.message
    assert len(r.warnings) == n_warnings, r.warnings


def test_single_symptom_warning_names_the_symptom(no_trained_gate):
    r = val.validate_symptoms("i have fever")
    assert "fever" in r.warnings[0] and "how long" in r.warnings[0]


def test_ner_only_symptoms_do_not_pass_the_fallback_gate(no_trained_gate):
    # The real NER model tags "making a noise" (and "hungry", "sad") as Sign_symptom at ~0.99.
    text = "My car is making a noise"
    fake = lambda t: [{"entity_group": "Sign_symptom", "word": "making a noise", "start": 10, "end": 24, "score": 1.0}]  # noqa: E731
    with patch.object(nlp, "get_ner_pipeline", return_value=fake):
        assert not val.validate_symptoms(text).is_valid


# ── Trained symptom gate ──────────────────────────────────────────────────────

def test_trained_gate_decides_over_the_lexicon():
    # Classifier says not medical -> rejected even though "tired" is a lexicon symptom
    with patch.object(val, "medical_text_probability", return_value=0.1):
        r = val.validate_symptoms("I'm tired of my job and want a vacation")
    assert not r.is_valid and "medical symptoms" in r.message
    # Classifier says medical -> accepted even though nothing is in the lexicon
    with patch.object(val, "medical_text_probability", return_value=0.9):
        assert val.validate_symptoms("my gums keep bleeding when I brush").is_valid


def test_warnings_still_come_from_the_lexicon_when_the_gate_accepts():
    with patch.object(val, "medical_text_probability", return_value=0.95):
        r = val.validate_symptoms("i have fever")
    assert r.is_valid and r.warnings and "fever" in r.warnings[0]


def test_symptom_count_for_warnings_includes_ner_symptoms():
    # "rash" isn't in the lexicon; the warning must not say "only one symptom (fever)"
    text = "my child has a rash and fever"
    fake = lambda t: [{"entity_group": "Sign_symptom", "word": "rash", "start": 15, "end": 19, "score": 0.99}]  # noqa: E731
    with patch.object(nlp, "get_ner_pipeline", return_value=fake), \
         patch.object(val, "medical_text_probability", return_value=0.99):
        r = val.validate_symptoms(text)
    assert r.is_valid and r.warnings == []


def test_medical_text_probability_is_a_logistic_on_the_embedding(tmp_path, monkeypatch):
    import json

    gate = tmp_path / "gate.json"
    gate.write_text(json.dumps({"embedding_model": "fake", "coef": [2.0, -1.0], "intercept": 0.5, "threshold": 0.5}))
    monkeypatch.setattr(val, "SYMPTOM_GATE_PATH", gate)
    with patch.object(val, "embed_texts", return_value=np.array([[1.0, 0.5]], dtype=np.float32)):
        p = val.medical_text_probability("anything")
    assert p == pytest.approx(1 / (1 + np.exp(-(2.0 - 0.5 + 0.5))))
    monkeypatch.setattr(val, "SYMPTOM_GATE_PATH", tmp_path / "missing.json")
    assert val.medical_text_probability("anything") is None


@needs_gate
@pytest.mark.parametrize("text,medical", [
    # New phrasings, in no training or test file
    ("I'm planning a vacation in Kerala next month", False),
    ("can you book a table for two at 8", False),
    ("my laptop fan is really loud", False),
    ("my throat is sore and I have a fever", True),
    ("my leg hurts after a fall", True),
    ("breathing is difficult since this morning", True),
])
def test_real_trained_gate(text, medical):
    assert val.validate_symptoms(text).is_valid is medical


def test_warnings_are_passed_through_run_validation_agent(no_trained_gate):
    with patch.object(val, "chest_xray_probability", return_value=(0.99, "a photograph")):
        r = val.run_validation_agent(_grey(), "i have fever")
    assert r.is_valid and r.warnings
