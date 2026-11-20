"""
agents/nlp_agent/agent.py

NLP Agent for HealthGuard AI.
- Symptom extraction = curated chest-focused symptom lexicon (whole-word, with
  synonyms) + biomedical NER model for anything the lexicon doesn't cover
- Clause-scoped negation detection (NegEx-style: "denies X", "no X", "X was denied")
- Rule-based severity scorer
- Urgency flag for critical symptoms (only when they are not negated)
"""

from __future__ import annotations
import re
import time
import logging

import torch
from transformers import (
    AutoTokenizer,
    AutoModelForTokenClassification,
    pipeline,
)

from core.state.clinical_state import (
    ClinicalState,
    NLPFindings,
    ClinicalEntity,
)
from monitoring.mlflow_tracking.tracker import MLflowTracker

logger = logging.getLogger(__name__)

# ── Biomedical NER model ──────────────────────────────────────────────────────
# DistilBERT trained on MACCROBAT case reports (107 entity types, e.g.
# Sign_symptom, Disease_disorder, Medication, Biological_structure).
BIOBERT_NER_MODEL = "d4data/biomedical-ner-all"

# ── Critical symptom keywords (trigger urgency flag) ─────────────────────────
CRITICAL_SYMPTOMS = {
    "chest pain", "shortness of breath", "difficulty breathing",
    "haemoptysis", "hemoptysis", "coughing blood", "respiratory failure",
    "cyanosis", "hypoxia", "cardiac arrest", "loss of consciousness", "syncope",
    "severe pain", "crushing pain",
}

# ── Symptom lexicon ───────────────────────────────────────────────────────────
# canonical name → phrases that mean it. The NER model alone misses common
# complaints (hemoptysis, fatigue, leg swelling) and splits others ("chest pain"
# → "chest" + "pain"), so the lexicon is the primary source for these.
# Canonical names match the critic's PATHOLOGY_SYMPTOM_MAP vocabulary.
SYMPTOM_LEXICON: dict[str, list[str]] = {
    # respiratory
    "cough": ["cough", "coughing", "coughs", "coughed"],
    "productive cough": ["productive cough", "wet cough", "cough with sputum", "cough with phlegm"],
    "dry cough": ["dry cough", "nonproductive cough", "non-productive cough"],
    "hemoptysis": ["hemoptysis", "haemoptysis", "coughing blood", "coughing up blood", "blood in sputum"],
    "shortness of breath": ["shortness of breath", "short of breath", "breathlessness", "breathless",
                            "out of breath", "difficulty breathing", "trouble breathing",
                            "breathing difficulty", "hard to breathe", "can't breathe", "cannot breathe"],
    "dyspnea": ["dyspnea", "dyspnoea", "dyspneic", "exertional dyspnea", "dyspnea on exertion"],
    "orthopnea": ["orthopnea", "orthopnoea"],
    "wheezing": ["wheezing", "wheeze", "wheezes"],
    "chest tightness": ["chest tightness", "tight chest", "chest pressure"],
    "sputum": ["sputum", "phlegm"],
    "stridor": ["stridor"],
    "cyanosis": ["cyanosis", "cyanotic", "blue lips"],
    "hypoxia": ["hypoxia", "hypoxemia", "hypoxaemia", "low oxygen", "desaturation"],
    "tachypnea": ["tachypnea", "tachypnoea", "rapid breathing"],
    "runny nose": ["runny nose", "nasal congestion", "blocked nose", "stuffy nose", "rhinorrhea", "rhinorrhoea"],
    "sneezing": ["sneezing", "sneezes"],
    "hoarseness": ["hoarseness", "hoarse voice", "hoarse"],
    "difficulty swallowing": ["difficulty swallowing", "dysphagia"],
    # cardiovascular / chest wall
    "chest pain": ["chest pain", "chest discomfort", "pleuritic chest pain", "pleuritic pain",
                   "pain in chest", "pain in my chest", "pain in the chest", "chest ache"],
    "chest injury": ["chest injury", "chest trauma", "rib pain", "rib fracture", "broken rib"],
    "palpitations": ["palpitations", "palpitation", "racing heart"],
    "syncope": ["syncope", "fainting", "fainted", "passed out", "loss of consciousness"],
    "edema": ["edema", "oedema", "leg swelling", "ankle swelling", "swollen legs", "swollen ankles",
              "peripheral edema", "pedal edema"],
    "diaphoresis": ["diaphoresis", "sweating", "sweaty"],
    # systemic
    "fever": ["fever", "fevers", "febrile", "pyrexia", "high temperature"],
    "chills": ["chills", "rigors", "shivering"],
    "night sweats": ["night sweats", "night sweat"],
    "fatigue": ["fatigue", "tiredness", "tired", "lethargy", "lethargic", "exhaustion"],
    "malaise": ["malaise", "unwell", "feeling unwell", "feels unwell", "general weakness", "weakness"],
    "loss of smell or taste": ["loss of smell", "loss of taste", "anosmia", "ageusia"],
    "neck lump": ["lump in the neck", "lump in my neck", "neck lump", "neck swelling", "swollen glands",
                  "swollen lymph nodes", "lymphadenopathy"],
    "weight loss": ["weight loss", "losing weight", "lost weight"],
    "loss of appetite": ["loss of appetite", "poor appetite", "anorexia"],
    "myalgia": ["myalgia", "body aches", "muscle aches", "muscle pain"],
    "headache": ["headache", "headaches"],
    "dizziness": ["dizziness", "dizzy", "lightheaded", "light-headed", "lightheadedness"],
    "confusion": ["confusion", "confused", "altered mental status"],
    "nausea": ["nausea", "nauseous"],
    "vomiting": ["vomiting", "vomited", "emesis"],
    "sore throat": ["sore throat"],
    "abdominal pain": ["abdominal pain", "stomach pain"],
    "back pain": ["back pain"],
}
_VARIANT_TO_CANONICAL = {v.lower(): canon for canon, variants in SYMPTOM_LEXICON.items() for v in variants}
# Longest phrases first so "productive cough" wins over "cough" at the same position.
_SYMPTOM_RE = re.compile(
    r"\b(" + "|".join(re.escape(v) for v in sorted(_VARIANT_TO_CANONICAL, key=len, reverse=True)) + r")\b",
    re.IGNORECASE,
)
_CRITICAL_RE = re.compile(
    r"\b(" + "|".join(re.escape(c) for c in sorted(CRITICAL_SYMPTOMS, key=len, reverse=True)) + r")\b",
    re.IGNORECASE,
)

# ── Severity keyword weights ───────────────────────────────────────────────────
SEVERITY_MODIFIERS = {
    "severe": 0.9, "extreme": 0.95, "critical": 1.0, "unbearable": 0.9,
    "moderate": 0.5, "mild": 0.2, "slight": 0.15, "minor": 0.1,
    "worsening": 0.7, "sudden": 0.7, "acute": 0.75, "chronic": 0.3,
}

# ── NER label mapping (model-specific) ────────────────────────────────────────
ENTITY_LABELS = {"SYMPTOM", "MEDICATION", "BODY_PART", "DIAGNOSIS", "PROCEDURE"}

# d4data/biomedical-ner-all emits MACCROBAT entity types. The previous mapping
# expected "B-SYMPTOM"-style labels from a different model, so every entity was
# dropped and the agent reported 0 symptoms for any input.
LABEL_REMAP = {
    "Sign_symptom": "SYMPTOM",
    "Disease_disorder": "DIAGNOSIS",
    "Medication": "MEDICATION",
    "Biological_structure": "BODY_PART",
    "Diagnostic_procedure": "PROCEDURE",
    "Therapeutic_procedure": "PROCEDURE",
}


def map_ner_label(raw_label: str) -> str | None:
    """Maps a NER model label to one of ENTITY_LABELS, or None to ignore it.

    Accepts aggregated labels ("Sign_symptom"), BIO-tagged ones ("B-Sign_symptom")
    and models that already emit our own names ("B-SYMPTOM").
    """
    label = raw_label[2:] if raw_label[:2] in ("B-", "I-") else raw_label
    if label in LABEL_REMAP:
        return LABEL_REMAP[label]
    return label.upper() if label.upper() in ENTITY_LABELS else None


# ── Singleton NER pipeline ────────────────────────────────────────────────────

_ner_pipeline = None


def get_ner_pipeline():
    global _ner_pipeline
    if _ner_pipeline is None:
        logger.info("[NLPAgent] Loading BioBERT NER pipeline...")
        tokenizer = AutoTokenizer.from_pretrained(BIOBERT_NER_MODEL)
        model = AutoModelForTokenClassification.from_pretrained(BIOBERT_NER_MODEL)
        _ner_pipeline = pipeline(
            "ner",
            model=model,
            tokenizer=tokenizer,
            aggregation_strategy="max",
            device=0 if torch.cuda.is_available() else -1,
        )
        logger.info("[NLPAgent] BioBERT NER loaded")
    return _ner_pipeline


# ── Negation detection ─────────────────────────────────────────────────────────

# NegEx-style: a trigger negates findings after it (pre) or before it (post),
# but only within the same clause and a few words. Matching is on whole words —
# the old substring check treated "noted", "unknown" and "abnormal" as "no".
NEGATION_TRIGGERS = {  # pre-entity
    "no", "not", "without", "denies", "denied", "denying", "never", "nor",
    "absence of", "no evidence of", "no signs of", "no history of",
    "rules out", "ruled out", "negative for", "free of",
}
POST_NEGATION_TRIGGERS = {"absent", "denied", "ruled out", "not present", "negative", "resolved"}

_PRE_NEG_RE = re.compile(
    r"\b(" + "|".join(re.escape(t) for t in sorted(NEGATION_TRIGGERS, key=len, reverse=True)) + r")\b",
    re.IGNORECASE,
)
_POST_NEG_RE = re.compile(
    r"^\W*(?:\w+\W+){0,2}?(?:is\s+|was\s+|were\s+|are\s+)?("
    + "|".join(re.escape(t) for t in sorted(POST_NEGATION_TRIGGERS, key=len, reverse=True))
    + r")\b",
    re.IGNORECASE,
)
# Negation stops at sentence punctuation and at words that start a new
# affirmative statement ("No fever, but reports cough").
_CLAUSE_BREAK_RE = re.compile(
    r"[.;:!?\n]|\b(?:but|however|although|though|except|yet|reports|reported|complains|"
    r"complaining|presents|presenting|endorses|admits|has|with)\b",
    re.IGNORECASE,
)
NEGATION_MAX_WORDS = 8  # max words between a pre-trigger and the entity


def is_negated(text: str, start: int, end: int) -> bool:
    """True if the span text[start:end] is negated within its own clause."""
    breaks_before = [m.end() for m in _CLAUSE_BREAK_RE.finditer(text, 0, start)]
    clause_start = breaks_before[-1] if breaks_before else 0
    next_break = _CLAUSE_BREAK_RE.search(text, end)
    clause_end = next_break.start() if next_break else len(text)

    for trig in _PRE_NEG_RE.finditer(text, clause_start, start):
        words_between = len(re.findall(r"\w+", text[trig.end():start]))
        if words_between <= NEGATION_MAX_WORDS:
            return True
    return bool(_POST_NEG_RE.match(text[end:clause_end]))


def detect_negation(text: str, entity_text: str) -> bool:
    """Negation check by entity text (first whole-word occurrence)."""
    m = re.search(r"\b" + re.escape(entity_text) + r"\b", text, re.IGNORECASE)
    return bool(m) and is_negated(text, m.start(), m.end())


# ── Severity scoring ──────────────────────────────────────────────────────────

def compute_severity_score(text: str, symptoms: list[str]) -> float:
    """
    Scores severity 0–1 based on:
    - Severity modifier keywords in the text
    - Number of symptoms found
    - Presence of urgency keywords
    """
    text_lower = text.lower()
    max_modifier_score = 0.0
    for modifier, weight in SEVERITY_MODIFIERS.items():
        if modifier in text_lower:
            max_modifier_score = max(max_modifier_score, weight)

    # Scale with number of symptoms (more = higher severity)
    symptom_load_score = min(1.0, len(symptoms) / 8.0) * 0.3

    # Base severity if no modifiers
    base = 0.3 if symptoms else 0.0

    score = max(base, max_modifier_score) * 0.7 + symptom_load_score
    return float(min(1.0, score))


def check_urgency(symptoms: list[str], text: str) -> bool:
    """Flags urgent cases requiring immediate attention.

    `symptoms` must be the non-negated symptoms. Critical phrases in the raw text
    count only if they aren't negated ("denies chest pain" is not urgent).
    """
    if {s.lower() for s in symptoms} & CRITICAL_SYMPTOMS:
        return True
    return any(not is_negated(text, m.start(), m.end()) for m in _CRITICAL_RE.finditer(text))


# ── Main NER extraction ───────────────────────────────────────────────────────

def extract_lexicon_symptoms(text: str) -> list[ClinicalEntity]:
    """Finds lexicon symptoms (whole-word, case-insensitive), named by canonical form."""
    return [
        ClinicalEntity(
            text=_VARIANT_TO_CANONICAL[m.group(0).lower()],
            label="SYMPTOM",
            start=m.start(),
            end=m.end(),
            confidence=1.0,
            negated=is_negated(text, m.start(), m.end()),
        )
        for m in _SYMPTOM_RE.finditer(text)
    ]


def extract_entities(text: str) -> list[ClinicalEntity]:
    """
    Lexicon symptoms first, then the NER model for everything else.
    An NER symptom overlapping a lexicon match is dropped — the lexicon span is
    the complete phrase ("chest pain" rather than the model's "pain").
    Returns ClinicalEntity objects sorted by position.
    """
    entities = extract_lexicon_symptoms(text)
    lexicon_spans = [(e.start, e.end) for e in entities]

    for ent in get_ner_pipeline()(text):
        label = map_ner_label(ent["entity_group"])
        if label is None:
            continue
        start, end = int(ent["start"]), int(ent["end"])
        if label == "SYMPTOM" and any(start < le and end > ls for ls, le in lexicon_spans):
            continue
        word = text[start:end].strip() or ent["word"].strip()
        entities.append(ClinicalEntity(
            text=word.lower() if label == "SYMPTOM" else word,
            label=label,
            start=start,
            end=end,
            confidence=float(ent["score"]),
            negated=is_negated(text, start, end),
        ))
    return sorted(entities, key=lambda e: e.start)


# (A spaCy dependency-parse negation pass used to run here. It negated the whole
# subtree under "not", so "does not smoke but has a cough" lost the cough. The
# clause-scoped is_negated() above handles these cases; see tests/unit/test_nlp.py.)


# ── Main agent function ───────────────────────────────────────────────────────

def run_nlp_agent(state: ClinicalState) -> ClinicalState:
    """
    LangGraph node: NLP Agent.
    Reads symptom_text from state, extracts clinical entities,
    scores severity, flags urgency, writes NLPFindings back.
    """
    start = time.time()
    tracker = MLflowTracker()
    text = state["symptom_text"]
    logger.info(f"[NLPAgent] Processing text ({len(text)} chars)")

    try:
        # 1. Lexicon + NER extraction, each entity with clause-scoped negation
        entities = extract_entities(text)

        # 2. Categorise
        symptoms = [e.text for e in entities if e.label == "SYMPTOM" and not e.negated]
        negated_symptoms = [e.text for e in entities if e.label == "SYMPTOM" and e.negated]
        medications = [e.text for e in entities if e.label == "MEDICATION"]
        body_parts = [e.text for e in entities if e.label == "BODY_PART"]

        # Remove duplicates preserving order
        symptoms = list(dict.fromkeys(symptoms))
        medications = list(dict.fromkeys(medications))

        # 3. Severity + urgency
        severity = compute_severity_score(text, symptoms)
        urgency = check_urgency(symptoms, text)

        elapsed = (time.time() - start) * 1000

        findings = NLPFindings(
            entities=entities,
            symptoms=symptoms,
            medications=medications,
            body_parts=body_parts,
            severity_score=severity,
            urgency_flag=urgency,
            negated_symptoms=negated_symptoms,
            raw_text=text,
            processing_time_ms=elapsed,
        )

        # 4. Log to MLflow
        tracker.log_metrics(state["mlflow_run_id"], {
            "nlp_entities_found": len(entities),
            "nlp_symptoms_count": len(symptoms),
            "nlp_severity_score": severity,
            "nlp_urgency_flag": int(urgency),
            "nlp_processing_ms": elapsed,
        })

        urgency_str = "⚠️ URGENT" if urgency else "routine"
        logger.info(
            f"[NLPAgent] Done. {len(symptoms)} symptoms, "
            f"severity={severity:.2f}, {urgency_str} in {elapsed:.0f}ms"
        )

        return {
            **state,
            "nlp_findings": findings,
            "status": "nlp_complete",
            "messages": state["messages"] + [{
                "role": "assistant",
                "agent": "nlp_agent",
                "content": (
                    f"NLP extraction complete. Symptoms identified: {', '.join(symptoms[:5])}. "
                    f"Severity score: {severity:.2f}. Urgency: {urgency_str}."
                ),
            }],
        }

    except Exception as e:
        logger.error(f"[NLPAgent] Error: {e}", exc_info=True)
        return {
            **state,
            "error_log": state["error_log"] + [f"NLPAgent: {str(e)}"],
        }
