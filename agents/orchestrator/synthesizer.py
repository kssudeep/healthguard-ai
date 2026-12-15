from __future__ import annotations
import time
import uuid
import logging
import json
from datetime import datetime
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import SystemMessage, HumanMessage
from pydantic import BaseModel, Field
from core.state.clinical_state import ClinicalState, ClinicalReport
from monitoring.mlflow_tracking.tracker import MLflowTracker
from config.settings import settings
from core.http_timeouts import GEMINI_TIMEOUT_S
from agents.orchestrator.imaging_check import (
    check_diagnosis_against_imaging,
    describe_imaging,
    score_status,
)

logger = logging.getLogger(__name__)

SYNTHESIZER_MODEL = "gemini-3.6-flash"


class ClinicalReportSchema(BaseModel):
    patient_summary: str = Field(description="2-3 sentence patient overview")
    imaging_impression: str = Field(description="What the X-ray model found — imaging only")
    clinical_impression: str = Field(description="What the symptoms and history suggest — independent of the X-ray")
    primary_diagnosis: str = Field(description="Most likely working diagnosis; says so if the X-ray does not show it")
    differential_diagnoses: list[str] = Field(description="2-4 alternative diagnoses")
    supporting_evidence: list[str] = Field(description="Evidence, each prefixed [X-ray], [Symptoms] or [Guidelines]")
    recommended_actions: list[str] = Field(description="Clinical recommendations")
    urgency_level: str = Field(description="routine | urgent | emergency")
    confidence_explanation: str = Field(description="Why this confidence level was assigned")


SYSTEM_PROMPT = """You are HealthGuard AI, an advanced clinical decision support system.
Output ONLY valid JSON matching the specified schema. No prose outside the JSON."""

RULES = """RULES — follow exactly:
1. "imaging_impression": describe ONLY what the X-ray model found. "detected" findings are present;
   "borderline" findings are indeterminate; "not detected" findings are not seen. Never describe a
   borderline or not-detected finding as present. If nothing is detected, say
   "No definite abnormality detected by the X-ray model".
2. "clinical_impression": what the symptoms and history suggest, independent of the X-ray.
3. "primary_diagnosis": the most likely working diagnosis. If the X-ray does not show it, the text
   must say so, e.g. "Suspected community-acquired pneumonia — not seen on X-ray".
4. "supporting_evidence": start every item with its source: "[X-ray]", "[Symptoms]" or "[Guidelines]".
   Only detected findings may be cited as [X-ray] evidence for a diagnosis.
5. When the X-ray and the symptoms disagree, say so explicitly and reflect it in "recommended_actions".
6. Borderline findings occur on almost all normal X-rays. Do not base the primary diagnosis or the
   differential diagnoses on them; mention them at most as indeterminate in "imaging_impression"."""


def _fallback_diagnosis(vision) -> str:
    """Diagnosis used when the LLM response can't be parsed: only a clearly detected finding counts."""
    if not vision:
        return "Undetermined"
    if vision.pathologies:
        return max(vision.pathologies, key=vision.pathologies.get)
    return "No definite abnormality detected on X-ray"


def _band_legend() -> str:
    t, m = settings.VISION_CONFIDENCE_THRESHOLD, settings.VISION_BORDERLINE_MARGIN
    return f"≥{t + m:.0%} detected · {t - m:.0%}–{t + m:.0%} borderline (indeterminate) · <{t - m:.0%} not detected"


def _vision_scores(vision) -> dict[str, float]:
    if not vision:
        return {}
    # Older findings objects may lack `scores`; fall back to what's available.
    return dict(vision.scores) if getattr(vision, "scores", None) else {**vision.borderline, **vision.pathologies}


def build_synthesis_prompt(state: ClinicalState) -> str:
    vision = state.get("vision_findings")
    nlp = state.get("nlp_findings")
    rag = state.get("rag_findings")
    critic = state.get("critic_evaluation")

    vision_section = "X-RAY MODEL FINDINGS (the only evidence about what the X-ray shows):\n"
    scores = _vision_scores(vision)
    if scores:
        t, m = settings.VISION_CONFIDENCE_THRESHOLD, settings.VISION_BORDERLINE_MARGIN
        vision_section += (
            f"  Score bands: >= {t + m:.0%} detected · {t - m:.0%}-{t + m:.0%} borderline (indeterminate, "
            f"do NOT treat as present) · < {t - m:.0%} not detected\n")
        for name, s in sorted(scores.items(), key=lambda x: -x[1]):
            vision_section += f"  - {name.replace('_', ' ')}: {s:.0%} — {score_status(s)}\n"
        vision_section += f"  Summary: {describe_imaging(scores)}\n"
        vision_section += f"  Image quality: {vision.image_quality_score:.0%}\n"
    else:
        vision_section += "  No X-ray findings available\n"

    nlp_section = "SYMPTOMS (from the patient's description):\n"
    if nlp:
        nlp_section += (
            f"  Symptoms: {', '.join(nlp.symptoms[:8]) or 'none identified'}\n"
            f"  Denied symptoms: {', '.join(nlp.negated_symptoms[:8]) or 'none'}\n"
            f"  Severity score: {nlp.severity_score:.2f}/1.0\n"
            f"  Urgency flag: {'YES' if nlp.urgency_flag else 'No'}\n"
            f"  Patient age: {state.get('patient_age', 'unknown')}, Sex: {state.get('patient_sex', 'unknown')}\n")
    else:
        nlp_section += "  No symptom findings available\n"

    rag_section = "CLINICAL GUIDELINES / EVIDENCE:\n"
    if rag and rag.retrieved_docs:
        for i, doc in enumerate(rag.retrieved_docs[:3], 1):
            rag_section += f"  [{i}] {doc.title}: {doc.content[:200]}...\n"
    else:
        rag_section += "  No clinical evidence retrieved\n"

    critic_section = "QUALITY ASSESSMENT:\n"
    if critic:
        critic_section += (
            f"  Overall confidence: {critic.overall_confidence:.1%}\n"
            f"  Flags: {'; '.join(critic.hallucination_flags) if critic.hallucination_flags else 'none'}\n")

    schema_instruction = """OUTPUT JSON:
{
  "patient_summary": "string",
  "imaging_impression": "string",
  "clinical_impression": "string",
  "primary_diagnosis": "string",
  "differential_diagnoses": ["string"],
  "supporting_evidence": ["string"],
  "recommended_actions": ["string"],
  "urgency_level": "routine|urgent|emergency",
  "confidence_explanation": "string"
}"""

    return "\n\n".join([vision_section, nlp_section, rag_section, critic_section, RULES, schema_instruction])


def _parse_llm_json(raw_content) -> dict:
    if isinstance(raw_content, str):
        clean = raw_content.strip()
    elif isinstance(raw_content, list):
        clean = "".join(
            item.get("text", "") if isinstance(item, dict) else str(item)
            for item in raw_content
        ).strip()
    else:
        clean = str(raw_content).strip()
    if clean.startswith("```"):
        clean = clean.split("```")[1]
        if clean.startswith("json"):
            clean = clean[4:]
    return json.loads(clean)


def _fallback_report(state: ClinicalState) -> dict:
    vision, nlp = state.get("vision_findings"), state.get("nlp_findings")
    symptoms = ", ".join(nlp.symptoms) if nlp and nlp.symptoms else "none identified"
    return {
        "patient_summary": "Analysis completed with parsing issues.",
        "imaging_impression": describe_imaging(_vision_scores(vision)),
        "clinical_impression": f"Reported symptoms: {symptoms}. Clinical interpretation unavailable.",
        "primary_diagnosis": _fallback_diagnosis(vision),
        "differential_diagnoses": [],
        "supporting_evidence": ["[X-ray] " + describe_imaging(_vision_scores(vision))],
        "recommended_actions": ["Consult a licensed radiologist"],
        "urgency_level": "urgent" if nlp and nlp.urgency_flag else "routine",
        "confidence_explanation": "Parsing error — manual review recommended",
    }


def run_synthesizer(state: ClinicalState) -> ClinicalState:
    start = time.time()
    tracker = MLflowTracker()
    logger.info("[Synthesizer] Generating clinical report")

    try:
        llm = ChatGoogleGenerativeAI(
            model=SYNTHESIZER_MODEL,
            google_api_key=settings.GOOGLE_API_KEY,
            temperature=0.15,
            # Thinking tokens count against max_output_tokens. At 1500, ~1200 went
            # to reasoning and the JSON was cut off (finish_reason=MAX_TOKENS),
            # so most reports fell back to "Analysis completed with parsing issues".
            max_output_tokens=8192,
            thinking_budget=1024,
            response_mime_type="application/json",
            timeout=GEMINI_TIMEOUT_S,
        )

        prompt = build_synthesis_prompt(state)
        messages = [SystemMessage(content=SYSTEM_PROMPT), HumanMessage(content=prompt)]
        raw_content = llm.invoke(messages).content

        try:
            report_data = _parse_llm_json(raw_content)
        except json.JSONDecodeError as e:
            logger.error(f"[Synthesizer] JSON parse error: {e}. Raw: {str(raw_content)[:200]}")
            report_data = _fallback_report(state)

        elapsed = (time.time() - start) * 1000
        critic = state.get("critic_evaluation")
        scores = _vision_scores(state.get("vision_findings"))
        primary = report_data.get("primary_diagnosis", "")
        # Deterministic check — independent of how the LLM worded things
        check = check_diagnosis_against_imaging(primary, scores)

        report = ClinicalReport(
            patient_summary=report_data.get("patient_summary", ""),
            primary_diagnosis=primary,
            imaging_impression=report_data.get("imaging_impression") or describe_imaging(scores),
            clinical_impression=report_data.get("clinical_impression", ""),
            imaging_verdict=check.verdict,
            imaging_check_summary=check.summary,
            imaging_scores={k: round(v, 4) for k, v in scores.items()},
            imaging_status={k: score_status(v) for k, v in scores.items()},
            imaging_bands=_band_legend(),
            differential_diagnoses=report_data.get("differential_diagnoses", []),
            supporting_evidence=report_data.get("supporting_evidence", []),
            recommended_actions=report_data.get("recommended_actions", []),
            urgency_level=report_data.get("urgency_level", "routine"),
            confidence_score=critic.overall_confidence if critic else 0.6,
            report_id=str(uuid.uuid4())[:8].upper(),
            generated_at=datetime.utcnow().isoformat() + "Z",
            llm_model=SYNTHESIZER_MODEL,
            total_pipeline_time_ms=(time.time() - state.get("pipeline_start_time", time.time())) * 1000,
        )

        tracker.log_metrics(state["mlflow_run_id"], {
            "synthesis_time_ms": elapsed,
            "report_confidence": report.confidence_score,
            "differentials_count": len(report.differential_diagnoses),
            "recommendations_count": len(report.recommended_actions),
        })
        tracker.log_param(state["mlflow_run_id"], "urgency_level", report.urgency_level)
        tracker.log_param(state["mlflow_run_id"], "primary_diagnosis", report.primary_diagnosis)
        tracker.log_param(state["mlflow_run_id"], "imaging_verdict", report.imaging_verdict)
        tracker.end_run(state["mlflow_run_id"])

        logger.info(f"[Synthesizer] Report {report.report_id}: {report.primary_diagnosis}, "
                    f"{report.urgency_level}, imaging {report.imaging_verdict}")

        return {
            **state,
            "final_report": report,
            "status": "complete",
            "messages": state["messages"] + [{
                "role": "assistant",
                "agent": "synthesizer",
                "content": f"Report {report.report_id}: {report.primary_diagnosis}. Urgency: {report.urgency_level}.",
            }],
        }

    except Exception as e:
        logger.error(f"[Synthesizer] Error: {e}", exc_info=True)
        return {
            **state,
            "error_log": state["error_log"] + [f"Synthesizer: {str(e)}"],
            "status": "failed",
        }
