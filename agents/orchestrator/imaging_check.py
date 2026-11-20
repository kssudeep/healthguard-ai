"""
agents/orchestrator/imaging_check.py

Deterministic check of whether the X-ray model's scores support a diagnosis.

The synthesizer LLM writes the diagnosis from symptoms, retrieved guidelines and
imaging together, and once presented "Community-Acquired Pneumonia" for an X-ray
on which the model scored Pneumonia at 4%. This check does not depend on the
LLM: it maps the diagnosis text to the X-ray findings that would show it and
reports what the scores say, and the UI shows that next to the diagnosis.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from config.settings import settings

DETECTED, BORDERLINE, NOT_DETECTED = "detected", "borderline", "not detected"

SUPPORTS = "supports"
DOES_NOT_SUPPORT = "does_not_support"
INCONCLUSIVE = "inconclusive"
NOT_ASSESSED = "not_assessed"

# Diagnosis wording -> X-ray findings that would show it. Infiltration is left out
# of pneumonia on purpose: the NIH "Infiltration" label is poorly defined and the
# model flags it on 41/80 normal Montgomery X-rays even after calibration.
DIAGNOSIS_FINDINGS: list[tuple[re.Pattern, list[str]]] = [
    (re.compile(p, re.IGNORECASE), findings) for p, findings in [
        (r"pneumonia|\bcap\b|consolidation|lobar|bronchopneumonia", ["Pneumonia", "Consolidation"]),
        (r"effusion|pleurisy|empyema|hydrothorax", ["Effusion"]),
        (r"pneumothorax", ["Pneumothorax"]),
        (r"cardiomegaly|heart failure|cardiac failure|\bchf\b|congestive", ["Cardiomegaly", "Edema"]),
        (r"o?edema", ["Edema"]),
        (r"atelectasis|collapse", ["Atelectasis"]),
        (r"emphysema|\bcopd\b", ["Emphysema"]),
        (r"fibrosis|interstitial lung|\bild\b", ["Fibrosis"]),
        (r"\bmass\b|tumou?r|cancer|malignan|carcinoma|neoplas|metasta", ["Mass", "Nodule"]),
        (r"nodule", ["Nodule", "Mass"]),
        (r"pleural thickening", ["Pleural_Thickening"]),
        (r"hernia", ["Hernia"]),
    ]
]
NORMAL_RE = re.compile(r"\bnormal\b|no acute|no significant|unremarkable|no (definite )?abnormalit", re.IGNORECASE)


def score_status(score: float, threshold: float | None = None, margin: float | None = None) -> str:
    """detected (>= t + m) / borderline (within m of t) / not detected (< t - m)."""
    t = settings.VISION_CONFIDENCE_THRESHOLD if threshold is None else threshold
    m = settings.VISION_BORDERLINE_MARGIN if margin is None else margin
    if score >= t + m:
        return DETECTED
    if score >= t - m:
        return BORDERLINE
    return NOT_DETECTED


def _fmt(name: str, score: float) -> str:
    return f"{name.replace('_', ' ')} {score:.0%}"


@dataclass
class ImagingCheck:
    verdict: str
    summary: str
    relevant: list[str] = field(default_factory=list)


def check_diagnosis_against_imaging(diagnosis: str, scores: dict[str, float]) -> ImagingCheck:
    if not scores:
        return ImagingCheck(NOT_ASSESSED, "No X-ray scores available.")

    relevant: list[str] = []
    for pattern, findings in DIAGNOSIS_FINDINGS:
        if pattern.search(diagnosis or ""):
            relevant += [f for f in findings if f in scores and f not in relevant]

    detected_any = [f for f, s in scores.items() if score_status(s) == DETECTED]
    if not relevant:
        if NORMAL_RE.search(diagnosis or ""):
            if detected_any:
                return ImagingCheck(DOES_NOT_SUPPORT, "X-ray model detected: "
                                    + ", ".join(_fmt(f, scores[f]) for f in detected_any) + ".")
            return ImagingCheck(SUPPORTS, "No definite abnormality detected by the X-ray model.")
        return ImagingCheck(NOT_ASSESSED, "The X-ray model has no finding for this diagnosis, "
                                          "so it can neither confirm nor rule it out.")

    by_status = {st: [f for f in relevant if score_status(scores[f]) == st]
                 for st in (DETECTED, BORDERLINE, NOT_DETECTED)}
    listed = lambda fs: ", ".join(_fmt(f, scores[f]) for f in fs)  # noqa: E731
    if by_status[DETECTED]:
        return ImagingCheck(SUPPORTS, f"Seen on X-ray: {listed(by_status[DETECTED])}.", relevant)
    if by_status[BORDERLINE]:
        return ImagingCheck(INCONCLUSIVE, f"Borderline on X-ray: {listed(by_status[BORDERLINE])}"
                            + (f"; not seen: {listed(by_status[NOT_DETECTED])}" if by_status[NOT_DETECTED] else "")
                            + ".", relevant)
    return ImagingCheck(DOES_NOT_SUPPORT, f"Not seen on X-ray: {listed(by_status[NOT_DETECTED])}.", relevant)


def describe_imaging(scores: dict[str, float]) -> str:
    """Plain-language imaging impression built only from the scores (used when the LLM fails)."""
    detected = sorted(((f, s) for f, s in scores.items() if score_status(s) == DETECTED), key=lambda x: -x[1])
    borderline = sorted(((f, s) for f, s in scores.items() if score_status(s) == BORDERLINE), key=lambda x: -x[1])
    if not scores:
        return "No X-ray findings available."
    parts = [("Detected: " + ", ".join(_fmt(f, s) for f, s in detected)) if detected
             else "No definite abnormality detected by the X-ray model"]
    if borderline:
        parts.append("borderline (indeterminate): " + ", ".join(_fmt(f, s) for f, s in borderline))
    return "; ".join(parts) + "."
