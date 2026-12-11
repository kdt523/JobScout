"""One place that talks to the model. Nodes call `structured()`; tests replace it with a fake."""

from functools import cache

from langchain_anthropic import ChatAnthropic
from pydantic import BaseModel

from scout.config import LLM_MODEL


@cache
def chat() -> ChatAnthropic:
    # The SDK retries rate limits and timeouts itself (max_retries).
    return ChatAnthropic(model=LLM_MODEL, max_tokens=8000, max_retries=3, default_request_timeout=120)


def structured[T: BaseModel](schema: type[T], system: str, user: str) -> T:
    # json_schema uses the API's native structured output. The default
    # "function_calling" method forces a tool call, which current Claude models reject.
    model = chat().with_structured_output(schema, method="json_schema")
    return model.invoke([("system", system), ("human", user)])
