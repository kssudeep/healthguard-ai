"""
Outbound calls must time out instead of hanging (core/http_timeouts.py).
No network: requests are built and run through the client's hooks, not sent.
"""

from unittest.mock import MagicMock, patch

import pytest
from huggingface_hub import get_session

import agents  # noqa: F401  (installs the Hub timeouts)
from core.http_timeouts import (
    GEMINI_TIMEOUT_S,
    GROQ_MAX_RETRIES,
    GROQ_TIMEOUT,
    HF_HUB_TIMEOUT,
    default_client_factory,
)


def _prepare(timeout):
    """Builds a Hub request the way huggingface_hub does and runs the client's request hooks on it.

    The client is httpx (huggingface_hub 1.x) or httpx2 (2.x): pass timeouts as
    numbers or (connect, read, write, pool) tuples, which both accept.
    """
    client = get_session()
    request = client.build_request("GET", "https://huggingface.co/api/models/x", timeout=timeout)
    for hook in client.event_hooks["request"]:
        hook(request)
    return request


class TestHubTimeouts:
    def test_hub_internals_still_where_expected(self):
        # If this fails, a huggingface_hub upgrade moved default_client_factory
        # and Hub requests are back to having no timeout.
        assert default_client_factory is not None

    def test_request_without_timeout_gets_default(self):
        # repo_info/model_info pass timeout=None: the call that hung on startup
        assert _prepare(timeout=None).extensions["timeout"] == HF_HUB_TIMEOUT

    def test_explicit_timeout_is_kept(self):
        # Downloads pass their own timeout; it must not be replaced
        assert _prepare(timeout=10).extensions["timeout"] == dict.fromkeys(HF_HUB_TIMEOUT, 10)

    def test_only_unset_phases_are_filled(self):
        timeouts = _prepare(timeout=(5.0, None, 5.0, 5.0)).extensions["timeout"]
        assert timeouts["connect"] == 5.0
        assert timeouts["read"] == HF_HUB_TIMEOUT["read"]

    def test_hub_request_hook_still_runs(self):
        # The Hub's own hook (offline mode, request IDs) must survive the wrapping
        assert "X-Amzn-Trace-Id" in _prepare(timeout=None).headers


class TestGroqTimeout:
    def test_critic_groq_call_has_timeout(self):
        from agents.critic_agent import agent as critic

        fake_llm = MagicMock()
        fake_llm.invoke.return_value.content = "CONFIDENCE: 0.9\nCRITIQUE: Consistent."
        with patch.object(critic, "ChatGroq", return_value=fake_llm) as chat_groq:
            confidence, _ = critic.llm_hallucination_check(None, None, None)

        assert confidence == 0.9
        kwargs = chat_groq.call_args.kwargs
        assert kwargs["request_timeout"] == GROQ_TIMEOUT
        assert kwargs["max_retries"] == GROQ_MAX_RETRIES

    def test_groq_client_receives_timeout(self):
        # ChatGroq must hand the timeout on to the Groq SDK client, not drop it
        from langchain_groq import ChatGroq

        llm = ChatGroq(model="m", groq_api_key="test", request_timeout=GROQ_TIMEOUT, max_retries=GROQ_MAX_RETRIES)
        assert llm.client._client.timeout == GROQ_TIMEOUT
        assert llm.client._client.max_retries == GROQ_MAX_RETRIES


class TestGeminiTimeout:
    def test_synthesizer_gemini_call_has_timeout(self):
        from agents.orchestrator import synthesizer as syn

        # Stop at construction: only the arguments matter here
        with patch.object(syn, "ChatGoogleGenerativeAI", side_effect=RuntimeError("stop")) as chat_gemini, \
                patch.object(syn, "MLflowTracker"):
            syn.run_synthesizer({"error_log": []})

        assert chat_gemini.call_args.kwargs["timeout"] == GEMINI_TIMEOUT_S

    def test_gemini_request_carries_timeout(self):
        # langchain sends the timeout per request (in ms), not on the client: check what reaches google-genai
        from google.genai.models import Models
        from langchain_google_genai import ChatGoogleGenerativeAI

        llm = ChatGoogleGenerativeAI(model="gemini-test", google_api_key="test", timeout=GEMINI_TIMEOUT_S)
        with patch.object(Models, "generate_content", side_effect=RuntimeError("stop")) as generate:
            with pytest.raises(Exception):
                llm.invoke("hi")

        assert generate.call_args.kwargs["config"].http_options.timeout == GEMINI_TIMEOUT_S * 1000
