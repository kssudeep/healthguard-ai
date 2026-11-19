"""
tests/unit/test_pipeline.py

LangGraph control flow: the reflection loop must terminate after
MAX_REFLECTIONS, and shared state must not be duplicated between nodes.

Vision / NLP / RAG / Synthesizer are replaced with fakes that return state the
same way the real agents do ({**state, "messages": state["messages"] + [...]}).
The real critic agent runs, with its scoring and LLM call stubbed so the
quality gate outcome is fixed.
"""
from collections import Counter
from unittest.mock import MagicMock, patch

import pytest

from agents.critic_agent.agent import MAX_REFLECTIONS
from core.state.clinical_state import ClinicalReport, NLPFindings, RAGFindings, RetrievedDocument, VisionFindings

MAX_NODE_RUNS = MAX_REFLECTIONS + 2   # fail fast instead of hanging if the loop never ends
MAX_MESSAGES = 50                      # fail fast instead of exhausting memory if state doubles


def _docs(n):
    return [RetrievedDocument(doc_id=str(i), source="pubmed", title="t", content="c",
                              relevance_score=0.9, dense_score=0.9, sparse_score=0.9) for i in range(n)]


@pytest.fixture
def pipeline():
    """Yields run(vision_confidence, quality_passes) -> (result, calls, synth_state)."""
    calls: Counter = Counter()
    captured = {}

    def fake(name, **updates):
        def node(state):
            calls[name] += 1
            assert calls[name] <= MAX_NODE_RUNS, f"{name} ran {calls[name]} times: reflection loop is not terminating"
            assert len(state["messages"]) <= MAX_MESSAGES, (
                f"messages grew to {len(state['messages'])} entries: state is being duplicated between nodes"
            )
            return {**state, **updates,
                    "messages": state["messages"] + [{"role": "assistant", "agent": name, "content": "ok"}]}
        return node

    def fake_synth(state):
        captured["state"] = state
        return {**state, "final_report": ClinicalReport(primary_diagnosis="x"), "status": "complete"}

    def run(vision_confidence: float, quality_passes: bool):
        score = 1.0 if quality_passes else 0.0
        vision = VisionFindings(top_finding="Pneumonia", confidence=vision_confidence)
        tracker = MagicMock()
        tracker.return_value.start_run.return_value = "test-run"  # must be serializable by the checkpointer
        with patch("agents.orchestrator.graph.run_vision_agent", fake("vision_agent", vision_findings=vision)), \
             patch("agents.orchestrator.graph.run_nlp_agent", fake("nlp_agent", nlp_findings=NLPFindings(symptoms=["cough"]))), \
             patch("agents.orchestrator.graph.run_rag_agent", fake("rag_agent", rag_findings=RAGFindings(retrieved_docs=_docs(5)))), \
             patch("agents.orchestrator.graph.run_synthesizer", fake_synth), \
             patch("agents.orchestrator.graph.MLflowTracker", tracker), \
             patch("agents.critic_agent.agent.MLflowTracker", tracker), \
             patch("agents.critic_agent.agent.check_vision_nlp_agreement", return_value=(score, [])), \
             patch("agents.critic_agent.agent.check_rag_coverage", return_value=(score, [])), \
             patch("agents.critic_agent.agent.llm_hallucination_check", return_value=(score, "")):
            from agents.orchestrator.graph import run_pipeline
            result = run_pipeline(image_path="/tmp/x.png", symptom_text="cough and fever for 3 days",
                                  patient_age=65, patient_sex="M")
        return result, calls, captured.get("state")

    return run


class TestReflectionLoop:
    def test_low_confidence_stops_after_max_reflections(self, pipeline):
        result, calls, synth_state = pipeline(vision_confidence=0.3, quality_passes=False)

        assert result["reflection_loops"] == MAX_REFLECTIONS
        # vision_confidence < 0.5 → supervisor re-runs the vision agent on each reflection
        assert calls["vision_agent"] == 1 + MAX_REFLECTIONS
        critic_msgs = [m for m in synth_state["messages"] if m.get("agent") == "critic_agent"]
        assert len(critic_msgs) == 1 + MAX_REFLECTIONS

    def test_quality_pass_goes_straight_to_synthesis(self, pipeline):
        result, calls, _ = pipeline(vision_confidence=0.9, quality_passes=True)

        assert result["reflection_loops"] == 0
        assert calls["vision_agent"] == 1
        assert calls["nlp_agent"] == 1


class TestStateIsNotDuplicated:
    def test_each_node_adds_exactly_one_message(self, pipeline):
        _, _, synth_state = pipeline(vision_confidence=0.9, quality_passes=True)
        # supervisor seeds 2 (system + user); vision, nlp, rag, critic add 1 each
        assert len(synth_state["messages"]) == 2 + 4

    def test_error_log_is_not_duplicated(self, pipeline):
        _, _, synth_state = pipeline(vision_confidence=0.3, quality_passes=False)
        assert synth_state["error_log"] == []
