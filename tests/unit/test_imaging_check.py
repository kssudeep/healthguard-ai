"""
tests/unit/test_imaging_check.py

The deterministic check of a diagnosis against the X-ray scores.
"""
import pytest

from agents.orchestrator import imaging_check as ic
from agents.vision_agent.agent import PATHOLOGY_CLASSES

# The scores from the user's upload (a normal-looking PA chest X-ray) that the LLM
# reported as "Community-Acquired Pneumonia".
USER_CASE = {c: 0.05 for c in PATHOLOGY_CLASSES} | {
    "Pleural_Thickening": 0.5003, "Pneumothorax": 0.498, "Infiltration": 0.492, "Nodule": 0.489,
    "Fibrosis": 0.473, "Consolidation": 0.368, "Pneumonia": 0.044,
}


def _scores(**overrides):
    return {c: 0.05 for c in PATHOLOGY_CLASSES} | overrides


@pytest.mark.parametrize("score,status", [
    (0.80, ic.DETECTED), (0.55, ic.DETECTED), (0.5499, ic.BORDERLINE), (0.5003, ic.BORDERLINE),
    (0.45, ic.BORDERLINE), (0.4499, ic.NOT_DETECTED), (0.04, ic.NOT_DETECTED),
])
def test_score_bands(score, status):
    assert ic.score_status(score) == status


def test_user_case_pneumonia_is_not_supported_by_the_xray():
    check = ic.check_diagnosis_against_imaging("Community-Acquired Pneumonia (CAP)", USER_CASE)
    assert check.verdict == ic.DOES_NOT_SUPPORT
    assert "Pneumonia 4%" in check.summary and "Consolidation 37%" in check.summary
    # Infiltration (borderline 49%) deliberately doesn't count towards pneumonia
    assert "Infiltration" not in check.summary


def test_detected_finding_supports_diagnosis():
    check = ic.check_diagnosis_against_imaging("Right pleural effusion", _scores(Effusion=0.83))
    assert check.verdict == ic.SUPPORTS and "Effusion 83%" in check.summary


def test_borderline_finding_is_inconclusive():
    check = ic.check_diagnosis_against_imaging("Pneumothorax", _scores(Pneumothorax=0.51))
    assert check.verdict == ic.INCONCLUSIVE and "Borderline" in check.summary


def test_any_detected_finding_among_several_conditions_supports():
    check = ic.check_diagnosis_against_imaging("Pneumonia with parapneumonic effusion",
                                               _scores(Effusion=0.7, Consolidation=0.3))
    assert check.verdict == ic.SUPPORTS


@pytest.mark.parametrize("diagnosis", ["Pulmonary tuberculosis", "Acute bronchitis", "Viral upper respiratory infection"])
def test_diagnoses_the_model_cannot_assess(diagnosis):
    assert ic.check_diagnosis_against_imaging(diagnosis, USER_CASE).verdict == ic.NOT_ASSESSED


def test_normal_diagnosis_is_checked_against_detected_findings():
    assert ic.check_diagnosis_against_imaging("Normal chest radiograph", USER_CASE).verdict == ic.SUPPORTS
    check = ic.check_diagnosis_against_imaging("No acute cardiopulmonary process", _scores(Effusion=0.9))
    assert check.verdict == ic.DOES_NOT_SUPPORT and "Effusion" in check.summary


def test_heart_failure_maps_to_cardiomegaly_and_edema():
    check = ic.check_diagnosis_against_imaging("Congestive heart failure", _scores(Edema=0.7))
    assert check.verdict == ic.SUPPORTS and "Edema" in check.summary


def test_no_scores():
    assert ic.check_diagnosis_against_imaging("Pneumonia", {}).verdict == ic.NOT_ASSESSED


def test_describe_imaging():
    assert ic.describe_imaging(_scores()) == "No definite abnormality detected by the X-ray model."
    text = ic.describe_imaging(USER_CASE)
    assert text.startswith("No definite abnormality") and "borderline" in text and "Pleural Thickening 50%" in text
    assert ic.describe_imaging(_scores(Effusion=0.8)).startswith("Detected: Effusion 80%")
