"""
core/http_timeouts.py

Timeouts for outbound calls to the Groq and Gemini APIs and the Hugging Face Hub.

Without them one unanswered connection attempt hangs a request forever.
Docker Desktop occasionally drops every SYN of a connection while new
connections to the same host go through, and since the API runs one pipeline
at a time (api/main.py), a job stuck that way also blocks every later job.
With a connect timeout the call fails after a few seconds and is retried on a
new connection, or falls back to a cached answer.
"""

import logging

import httpx
from huggingface_hub import set_client_factory

try:
    # Not public API: the Hub's own client, whose request hook enforces
    # HF_HUB_OFFLINE and adds request IDs. Wrapped, not replaced, to keep those.
    from huggingface_hub.utils._http import default_client_factory
except ImportError:  # moved in a newer huggingface_hub; tests/unit/test_http_timeouts.py flags it
    default_client_factory = None

logger = logging.getLogger(__name__)

# Critic agent's Groq call. On a timeout the Groq SDK retries up to
# GROQ_MAX_RETRIES times on a new connection; if all fail, the critic falls
# back to "LLM evaluation unavailable" and the report is still produced.
GROQ_TIMEOUT = httpx.Timeout(30.0, connect=10.0)
GROQ_MAX_RETRIES = 2

# Synthesizer's Gemini call. google-genai has one timeout for the whole request
# (connecting and generating), so it must cover writing a full report: those
# usually take 2-8 s, but over 70 s when Gemini is under high demand (30 s
# failed those with 504 DEADLINE_EXCEEDED). A dropped connection costs this
# long before the SDK retries on a new connection. Retries stay at langchain's
# default (6 attempts in total), which also rides out the free tier's 429 rate
# limits; if every attempt fails (about 9 minutes at worst), the synthesizer
# marks the job failed.
GEMINI_TIMEOUT_S = 90.0

# Hub requests that set no timeout of their own, such as the repo_info call
# transformers makes on every from_pretrained to resolve the model revision.
# On a timeout the Hub uses the commit hash cached on disk, so models that are
# already downloaded still load. Downloads set their own timeout (10 s,
# HF_HUB_DOWNLOAD_TIMEOUT) and are left alone.
# A plain dict (seconds per phase), not an httpx.Timeout: huggingface_hub 1.x
# uses httpx, 2.x uses its fork httpx2, and both read this per-request format.
HF_HUB_TIMEOUT = {"connect": 10.0, "read": 30.0, "write": 30.0, "pool": 30.0}


def _fill_missing_timeouts(request) -> None:
    """Request hook (httpx or httpx2): gives any phase with no limit the Hub default.

    Done per request because the Hub passes timeout=None explicitly, which
    overrides a timeout set on the client.
    """
    current = request.extensions.get("timeout", {})
    request.extensions["timeout"] = {
        phase: current.get(phase) if current.get(phase) is not None else default
        for phase, default in HF_HUB_TIMEOUT.items()
    }


def _hf_client_with_timeouts():
    """The Hub's default client (httpx or httpx2) plus _fill_missing_timeouts."""
    client = default_client_factory()
    hooks = client.event_hooks
    client.event_hooks = {**hooks, "request": [*hooks["request"], _fill_missing_timeouts]}
    return client


def install_hf_hub_timeouts() -> None:
    """Makes every huggingface_hub request time out instead of hanging. Safe to call more than once."""
    if default_client_factory is None:
        logger.warning("huggingface_hub moved default_client_factory: Hub requests have no timeout")
        return
    set_client_factory(_hf_client_with_timeouts)
