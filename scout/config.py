"""Settings loaded once from .env. Fails fast with a clear message if a key is missing."""

import os

from dotenv import load_dotenv

load_dotenv()


def _require(name: str) -> str:
    value = os.getenv(name, "").strip()
    if not value:
        raise RuntimeError(f"Missing {name}. Copy .env.example to .env and set it.")
    return value


def llm_model() -> str:
    """Model as "provider:model", e.g. google_genai:<name> or anthropic:claude-opus-5-5."""
    return _require("LLM_MODEL")


MAX_CLARIFY_ROUNDS = 2   # pauses for questions before proceeding on stated assumptions
MAX_QUESTIONS = 3        # per pause, as the brief requires


def adzuna_credentials() -> tuple[str, str]:
    return _require("ADZUNA_APP_ID"), _require("ADZUNA_APP_KEY")
