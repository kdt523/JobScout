"""One place that talks to the model. Nodes call `structured()` and `tool_calls()`; tests replace them with fakes.

Resilience: each model retries per-minute rate limits patiently; if a model still fails (daily quota
used up, malformed output, outage), the call falls back to the next model in LLM_FALLBACK_MODELS.
"""

import sys
from collections.abc import Callable
from functools import cache

from langchain_core.language_models import BaseChatModel
from langchain_core.runnables import Runnable
from pydantic import BaseModel

from scout.config import llm_fallbacks, llm_model

RETRY_WAIT = {"initial": 10, "max": 60}  # seconds; free tiers allow only a few requests per minute
ATTEMPTS = 4      # waits of about 10, 20 and 40 s between them span a full per-minute window
TIMEOUT = 120     # seconds per request


def _build(spec: str) -> tuple[BaseChatModel, type[Exception]]:
    """Build one model from "provider:model", plus that provider's rate-limit error.

    The SDKs' own retries are switched off: they retry a used-up daily quota as if it were a per-minute limit,
    and stacked under resilient() they multiplied each failure into dozens of rejected requests.
    """
    provider, _, name = spec.partition(":")
    if provider == "google_genai":
        from langchain_google_genai import ChatGoogleGenerativeAI
        from langchain_google_genai.chat_models import GoogleRateLimitError
        # max_retries=1 means a single request: 0 would mean "use the SDK default" (5 retries).
        model = ChatGoogleGenerativeAI(model=name, max_output_tokens=32000, timeout=TIMEOUT, max_retries=1)
        return model, GoogleRateLimitError
    if provider == "anthropic":
        from anthropic import RateLimitError
        from langchain_anthropic import ChatAnthropic
        model = ChatAnthropic(model=name, max_tokens=16000, default_request_timeout=TIMEOUT, max_retries=0)
        return model, RateLimitError
    raise RuntimeError(f"Unsupported provider in '{spec}'. Use google_genai:<model> or anthropic:<model>.")


@cache
def _models() -> tuple[list[BaseChatModel], tuple[type[Exception], ...]]:
    built = [_build(spec) for spec in [llm_model(), *llm_fallbacks()]]
    return [m for m, _ in built], tuple({e for _, e in built})


def resilient(runnables: list[Runnable], rate_limit_errors: tuple[type[Exception], ...]) -> Runnable:
    """Retry each runnable on per-minute rate limits, then fall back along the list on any failure."""

    def per_minute(e: BaseException) -> bool:  # a daily quota will not reset in time: fall back instead
        if not isinstance(e, rate_limit_errors):
            return False
        daily = "PerDay" in str(e)
        # Say so, so a wait never looks like a freeze.
        print("  (model's daily quota is used up: switching to the fallback model)" if daily else
              "  (model rate limit reached: waiting, then retrying)", file=sys.stderr, flush=True)
        return not daily

    retried = [r.with_retry(retry_if_exception_type=per_minute, exponential_jitter_params=RETRY_WAIT,
                            stop_after_attempt=ATTEMPTS) for r in runnables]
    return retried[0].with_fallbacks(retried[1:]) if len(retried) > 1 else retried[0]


def _invoke(adapt: Callable[[BaseChatModel], Runnable], system: str, user: str):
    models, errors = _models()
    return resilient([adapt(m) for m in models], errors).invoke([("system", system), ("human", user)])


def tool_calls(tools: list, system: str, user: str) -> list[dict]:
    """Let the model decide which tool calls to make. Returns them without running them."""
    return _invoke(lambda m: m.bind_tools(tools), system, user).tool_calls


def structured[T: BaseModel](schema: type[T], system: str, user: str) -> T:
    # json_schema uses the provider's native structured output, which the API enforces.
    # (On Claude, the "function_calling" method forces a tool call, which current models reject.)
    return _invoke(lambda m: m.with_structured_output(schema, method="json_schema"), system, user)
