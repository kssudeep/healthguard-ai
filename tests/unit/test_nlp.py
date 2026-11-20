"""
tests/unit/test_nlp.py

Symptom extraction, negation and urgency. The NER model is replaced with a fake
that returns fixed entities, so these tests don't download any model.
"""
from unittest.mock import MagicMock, patch

import pytest

from agents.nlp_agent import agent as nlp


def _fake_ner(*entities):
    """entities: (label, word) pairs; each word's start/end is located in the input text."""
    def run(text):
        out = []
        for label, word in entities:
            start = text.lower().index(word.lower())
            out.append({"entity_group": label, "word": word, "start": start, "end": start + len(word), "score": 0.99})
        return out
    return run


def _symptoms(text, *ner_entities):
    with patch.object(nlp, "get_ner_pipeline", return_value=_fake_ner(*ner_entities)):
        ents = nlp.extract_entities(text)
    syms = [e for e in ents if e.label == "SYMPTOM"]
    return [e.text for e in syms if not e.negated], [e.text for e in syms if e.negated], ents


# ── NER label mapping ─────────────────────────────────────────────────────────

@pytest.mark.parametrize(("raw", "expected"), [
    ("Sign_symptom", "SYMPTOM"), ("B-Sign_symptom", "SYMPTOM"), ("Disease_disorder", "DIAGNOSIS"),
    ("Medication", "MEDICATION"), ("Biological_structure", "BODY_PART"),
    ("Therapeutic_procedure", "PROCEDURE"), ("B-SYMPTOM", "SYMPTOM"),
    ("Age", None), ("Duration", None), ("Detailed_description", None),
])
def test_map_ner_label(raw, expected):
    assert nlp.map_ner_label(raw) == expected


def test_ner_symptom_labels_are_kept():
    # Regression: d4data labels ("Sign_symptom") used to be dropped entirely.
    found, _, _ = _symptoms("Patient reports pruritus.", ("Sign_symptom", "pruritus"))
    assert found == ["pruritus"]


# ── Extraction ────────────────────────────────────────────────────────────────

def test_lexicon_finds_symptoms_the_model_misses():
    found, _, _ = _symptoms("Elderly female with leg swelling, orthopnea and fatigue.")
    assert found == ["edema", "orthopnea", "fatigue"]


def test_longest_phrase_wins_and_ner_fragment_is_dropped():
    # The model returns "pain" for "chest pain" and "cough" inside "productive cough".
    found, _, ents = _symptoms(
        "Sharp chest pain and productive cough.",
        ("Biological_structure", "chest"), ("Sign_symptom", "pain"), ("Sign_symptom", "cough"),
    )
    assert found == ["chest pain", "productive cough"]
    assert ("BODY_PART", "chest") in [(e.label, e.text) for e in ents]


def test_synonyms_map_to_canonical_names():
    found, _, _ = _symptoms("Breathlessness, dyspnoea, febrile and coughing up blood.")
    assert found == ["shortness of breath", "dyspnea", "fever", "hemoptysis"]


def test_whole_words_only():
    found, _, _ = _symptoms("Feverfew tea and a coughdrop.")  # no "fever", no "cough"
    assert found == []


# ── Negation ──────────────────────────────────────────────────────────────────

@pytest.mark.parametrize(("text", "affirmed", "negated"), [
    # "noted" contains "no" — must not negate (old substring bug)
    ("Patient noted fever and night sweats for two weeks, no hemoptysis.",
     ["fever", "night sweats"], ["hemoptysis"]),
    # negation must not cross a sentence boundary (old 60-char window bug)
    ("No fever. Complains of wheezing and chest tightness.", ["wheezing", "chest tightness"], ["fever"]),
    # a negated list
    ("Denies chest pain, shortness of breath or palpitations.", [], ["chest pain", "shortness of breath", "palpitations"]),
    # post-negation
    ("Hemoptysis was denied.", [], ["hemoptysis"]),
    # "but" ends the negation scope (spaCy used to negate everything after "not")
    ("Patient does not smoke but has a productive cough and chills.", ["productive cough", "chills"], []),
    ("Cough for 3 weeks with weight loss; no fever, no night sweats, but reports fatigue.",
     ["cough", "weight loss", "fatigue"], ["fever", "night sweats"]),
    ("Presents with severe chest pain and fever.", ["chest pain", "fever"], []),
])
def test_negation(text, affirmed, negated):
    found, neg, _ = _symptoms(text)
    assert found == affirmed
    assert neg == negated


def test_detect_negation_by_entity_text():
    assert nlp.detect_negation("Patient denies any chest pain or shortness of breath", "shortness of breath")
    assert not nlp.detect_negation("Patient noted chest pain", "chest pain")


# ── Urgency ───────────────────────────────────────────────────────────────────

@pytest.mark.parametrize(("text", "urgent"), [
    ("Sudden sharp chest pain after a long flight.", True),
    ("65 year old with cough. Denies chest pain.", False),        # used to be urgent
    ("Fever and night sweats, no hemoptysis.", False),             # used to be urgent
    ("Acute respiratory failure.", True),                          # critical phrase not in lexicon
    ("No signs of respiratory failure.", False),
])
def test_urgency_ignores_negated_critical_symptoms(text, urgent):
    found, _, _ = _symptoms(text)
    assert nlp.check_urgency(found, text) is urgent


# ── Agent node ────────────────────────────────────────────────────────────────

def test_run_nlp_agent_end_to_end():
    text = "65 year old male with productive cough, fever and shortness of breath for 3 days. Denies chest pain."
    state = {"symptom_text": text, "mlflow_run_id": "r", "messages": [], "error_log": []}
    with patch.object(nlp, "get_ner_pipeline", return_value=_fake_ner(("Sign_symptom", "cough"))), \
         patch.object(nlp, "MLflowTracker", MagicMock()):
        out = nlp.run_nlp_agent(state)
    f = out["nlp_findings"]
    assert f.symptoms == ["productive cough", "fever", "shortness of breath"]
    assert f.negated_symptoms == ["chest pain"]
    assert f.urgency_flag is True          # shortness of breath is critical
    assert f.severity_score > 0
