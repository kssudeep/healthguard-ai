"""
tests/unit/test_synthesizer.py

The synthesizer keeps imaging and symptoms separate and attaches the
deterministic imaging check. The LLM is faked.
"""
import json
from unittest.mock import MagicMock, patch

from agents.orchestrator import synthesizer as syn
from agents.vision_agent.agent import PATHOLOGY_CLASSES
from core.state.clinical_state import NLPFindings, VisionFindings

USER_CASE = {c: 0.05 for c in PATHOLOGY_CLASSES} | {
    "Pleural_Thickening": 0.5003, "Pneumothorax": 0.498, "Infiltration": 0.492,
    "Consolidation": 0.368, "Pneumonia": 0.044,
}


def _state(scores=USER_CASE):
    vision = VisionFindings(
        scores=scores,
        pathologies={k: v for k, v in scores.items() if v >= 0.55},
        borderline={k: v for k, v in scores.items() if 0.45 <= v < 0.55},
        top_finding=max(scores, key=scores.get), confidence=max(scores.values()),
    )
    nlp = NLPFindings(symptoms=["productive cough", "fever", "shortness of breath", "chest pain"], urgency_flag=True)
    return {"vision_findings": vision, "nlp_findings": nlp, "rag_findings": None, "critic_evaluation": None,
            "patient_age": 45, "patient_sex": "M", "mlflow_run_id": "r", "messages": [], "error_log": [],
            "pipeline_start_time": 0.0}


def _run(llm_text):
    llm = MagicMock()
    llm.return_value.invoke.return_value = MagicMock(content=llm_text)
    with patch.object(syn, "ChatGoogleGenerativeAI", llm), patch.object(syn, "MLflowTracker", MagicMock()):
        return syn.run_synthesizer(_state()), llm


def test_prompt_lists_every_score_with_its_band_and_the_rules():
    prompt = syn.build_synthesis_prompt(_state())
    assert "Pleural Thickening: 50% — borderline" in prompt
    assert "Pneumonia: 4% — not detected" in prompt
    assert "do NOT treat as present" in prompt
    assert '"imaging_impression"' in prompt and '"clinical_impression"' in prompt
    assert "not seen on X-ray" in prompt          # rule 3's required wording
    assert "Denied symptoms" in prompt


def test_report_carries_imaging_check_independent_of_llm_wording():
    llm_json = json.dumps({
        "patient_summary": "45M with cough and fever.",
        "imaging_impression": "No definite abnormality detected by the X-ray model.",
        "clinical_impression": "Symptoms suggest community-acquired pneumonia.",
        "primary_diagnosis": "Community-Acquired Pneumonia (CAP)",   # LLM forgot to say "not seen"
        "differential_diagnoses": ["Acute bronchitis"],
        "supporting_evidence": ["[Symptoms] fever and productive cough"],
        "recommended_actions": ["Clinical examination"],
        "urgency_level": "urgent", "confidence_explanation": "x",
    })
    out, _ = _run(llm_json)
    r = out["final_report"]
    assert r.imaging_verdict == "does_not_support"
    assert "Pneumonia 4%" in r.imaging_check_summary
    assert r.imaging_status["Pleural_Thickening"] == "borderline"
    assert r.imaging_status["Pneumonia"] == "not detected"
    assert r.clinical_impression.startswith("Symptoms suggest")
    assert "borderline" in r.imaging_bands


def test_fallback_report_is_built_from_scores_only():
    out, _ = _run("this is not json {")
    r = out["final_report"]
    assert r.primary_diagnosis == "No definite abnormality detected on X-ray"
    assert r.imaging_impression.startswith("No definite abnormality detected by the X-ray model")
    assert "productive cough" in r.clinical_impression
    assert r.imaging_verdict == "supports"     # "no abnormality" vs no detected finding
