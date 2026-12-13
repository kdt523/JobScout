"""Retry and fallback behaviour of the model wrapper, with fake runnables instead of real models."""

from langchain_core.runnables import RunnableLambda

from scout import llm


class RateLimit(Exception):
    pass


def flaky(errors: list[Exception], calls: list[str], name: str):
    """A runnable that raises the scripted errors in order, then answers with its name."""
    def run(_):
        calls.append(name)
        if errors:
            raise errors.pop(0)
        return name
    return RunnableLambda(run)


def test_per_minute_limit_is_retried_on_same_model(monkeypatch):
    monkeypatch.setattr(llm, "RETRY_WAIT", {"initial": 0, "max": 0})
    calls = []
    primary = flaky([RateLimit("PerMinute quota"), RateLimit("PerMinute quota")], calls, "primary")
    backup = flaky([], calls, "backup")
    assert llm.resilient([primary, backup], (RateLimit,)).invoke("x") == "primary"
    assert calls == ["primary"] * 3


def test_daily_quota_falls_back_without_retrying():
    calls = []
    primary = flaky([RateLimit("GenerateRequestsPerDayPerProjectPerModel-FreeTier")], calls, "primary")
    backup = flaky([], calls, "backup")
    assert llm.resilient([primary, backup], (RateLimit,)).invoke("x") == "backup"
    assert calls == ["primary", "backup"]


def test_malformed_output_falls_back():
    calls = []
    primary = flaky([ValueError("invalid JSON")], calls, "primary")
    backup = flaky([], calls, "backup")
    assert llm.resilient([primary, backup], (RateLimit,)).invoke("x") == "backup"


def test_sdk_retries_are_off_so_only_resilient_retries(monkeypatch):
    monkeypatch.setenv("GOOGLE_API_KEY", "test-key")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    gemini, _ = llm._build("google_genai:gemini-test")
    claude, _ = llm._build("anthropic:claude-test")
    assert gemini.max_retries == 1  # the Google SDK reads 1 as "one request, no retries"
    assert claude.max_retries == 0


def test_per_minute_limit_gives_up_after_the_attempt_cap(monkeypatch):
    monkeypatch.setattr(llm, "RETRY_WAIT", {"initial": 0, "max": 0})
    calls = []
    primary = flaky([RateLimit("PerMinute")] * 10, calls, "primary")
    backup = flaky([], calls, "backup")
    assert llm.resilient([primary, backup], (RateLimit,)).invoke("x") == "backup"
    assert calls.count("primary") == llm.ATTEMPTS
