"""The graph state: the single record every node reads from and writes to."""

import operator
from typing import Annotated, TypedDict

from scout.schemas import RoleSpec, SearchPlan


class Clarification(TypedDict):
    question: str
    answer: str


class ScoutState(TypedDict):
    request: str                   # raw hiring request as typed by the user
    spec: RoleSpec | None          # normalised role, location and optional details
    is_clear: bool                 # latest verdict: can we search with this spec?
    questions: list[str]           # questions waiting for the user (empty when none)
    clarifications: Annotated[list[Clarification], operator.add]  # every Q&A so far, appended
    clarify_rounds: int            # how many times we have paused to ask
    assumptions: list[str]         # guesses made to fill gaps; shown in the brief's run notes
    plan: SearchPlan | None        # titles, location, country and date range for the jobs API


def initial_state(request: str) -> ScoutState:
    return ScoutState(
        request=request.strip(), spec=None, is_clear=False, questions=[],
        clarifications=[], clarify_rounds=0, assumptions=[], plan=None,
    )
