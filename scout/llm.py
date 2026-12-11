"""One place that talks to the model. Nodes call `structured()`; tests replace it with a fake."""

from functools import cache

from langchain_core.language_models import BaseChatModel
from pydantic import BaseModel

from scout.config import llm_model


@cache
def chat() -> BaseChatModel:
    """Build the model named in LLM_MODEL as "provider:model". Retries on rate limits and timeouts are built in."""
    provider, _, name = llm_model().partition(":")
    if provider == "google_genai":
        from langchain_google_genai import ChatGoogleGenerativeAI
        return ChatGoogleGenerativeAI(model=name, max_output_tokens=8000, max_retries=3, timeout=120)
    if provider == "anthropic":
        from langchain_anthropic import ChatAnthropic
        return ChatAnthropic(model=name, max_tokens=8000, max_retries=3, default_request_timeout=120)
    raise RuntimeError(f"Unsupported LLM_MODEL provider '{provider}'. Use google_genai:<model> or anthropic:<model>.")


def tool_calls(tools: list, system: str, user: str) -> list[dict]:
    """Let the model decide which tool calls to make. Returns them without running them."""
    return chat().bind_tools(tools).invoke([("system", system), ("human", user)]).tool_calls


def structured[T: BaseModel](schema: type[T], system: str, user: str) -> T:
    # json_schema uses the provider's native structured output, which the API enforces.
    # (On Claude, the "function_calling" method forces a tool call, which current models reject.)
    model = chat().with_structured_output(schema, method="json_schema")
    return model.invoke([("system", system), ("human", user)])
