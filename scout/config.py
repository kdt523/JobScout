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


def llm_fallbacks() -> list[str]:
    """Optional comma-separated models to try, in order, when the main one fails."""
    return [s.strip() for s in os.getenv("LLM_FALLBACK_MODELS", "").split(",") if s.strip()]


MAX_CLARIFY_ROUNDS = 2   # pauses for questions before proceeding on stated assumptions
MAX_QUESTIONS = 3        # per pause, as the brief requires
MAX_PLAN_EDITS = 2       # times the user may send the search plan back for changes

# Fetching. The Adzuna key is limited, so every call is budgeted.
RESULTS_PER_PAGE = 50    # postings per API call
TARGET_POSTINGS = (20, 50)  # bounds on the plan's target sample; fewer relevant postings triggers a broader search
MAX_FETCH_ROUNDS = 3     # first search + at most 2 broadenings, as the brief requires
MAX_CALLS_PER_ROUND = 2  # live API calls the model may make per round

# Analysis
SKILL_BATCH_SIZE = 200   # postings per skill-extraction call; more than this are split into batches

# Confidence tags: (High at or above, Medium at or above) postings behind a finding; below is Low.
# Market-wide counts need a broad sample to generalise. A median is fairly stable from about 30
# stated salaries and too noisy below 10. A skill named by 15+ postings is a clear pattern; under 5 is anecdote.
CONFIDENCE_DEMAND = (50, 20)
CONFIDENCE_PAY = (30, 10)
CONFIDENCE_SKILLS = (15, 5)
MIN_PAY_FOR_BAND = 5     # fewer stated salaries than this: no salary band is recommended


def adzuna_credentials() -> tuple[str, str]:
    return _require("ADZUNA_APP_ID"), _require("ADZUNA_APP_KEY")
