"""The graph state: the single record every node reads from and writes to."""

import operator
from typing import Annotated, TypedDict

from scout.analysis import Demand, Pay, Skill
from scout.schemas import MarketBrief, RoleSpec, SearchPlan
from scout.tools import Posting


class Clarification(TypedDict):
    question: str
    answer: str


class SearchLog(TypedDict):
    args: dict              # exactly what the model passed to search_jobs
    returned: int           # postings the API returned for this call
    added: int              # of those, relevant and not duplicates
    off_role: dict[str, str]  # id -> title of postings returned but left out as a different occupation
    total: int | None       # matches the API reports across all pages
    from_cache: bool
    error: str | None


class SkillJob(TypedDict):
    """One batch of postings sent to extract_skills; batches run in parallel via Send."""
    start: int              # index of the batch's first posting in state["postings"]
    postings: list[Posting]


class SkillBatch(TypedDict):
    start: int
    skills: list[list[str]]  # skills per posting, in batch order
    error: str | None        # set if the model failed on this batch


class Analysis(TypedDict):
    demand: Demand
    pay: Pay
    skills: list[Skill]
    skills_extracted: int   # postings the model returned skills for (the base for skill shares)


class ScoutState(TypedDict):
    request: str                   # raw hiring request as typed by the user
    spec: RoleSpec | None          # normalised role, location and optional details
    is_clear: bool                 # latest verdict: can we search with this spec?
    questions: list[str]           # questions waiting for the user (empty when none)
    clarifications: Annotated[list[Clarification], operator.add]  # every Q&A so far, appended
    clarify_rounds: int            # how many times we have paused to ask
    assumptions: list[str]         # guesses made to fill gaps; shown in the brief's run notes
    plan: SearchPlan | None        # titles, location, country, date range and target count for the jobs API
    review_plan: bool              # pause for the user to approve or change the plan before searching
    plan_feedback: Annotated[list[str], operator.add]  # changes the user asked for, appended
    plan_approved: bool            # the user approved the plan (or the edit limit was reached)
    postings: Annotated[list[Posting], operator.add]  # relevant, de-duplicated postings, appended per round
    searches: Annotated[list[SearchLog], operator.add]  # every search call made, for run notes and debugging
    fetch_rounds: int              # search rounds done (first search + broadenings)
    notes: Annotated[list[str], operator.add]  # run notes: broadenings, API errors, shortfalls
    skill_batches: Annotated[list[SkillBatch], operator.add]  # results of the parallel skill batches
    analysis: Analysis | None      # demand, pay and skills, all computed from the postings
    brief: MarketBrief | None      # the final structured brief


def initial_state(request: str, review_plan: bool = False) -> ScoutState:
    return ScoutState(
        request=request.strip(), spec=None, is_clear=False, questions=[],
        clarifications=[], clarify_rounds=0, assumptions=[], plan=None,
        review_plan=review_plan, plan_feedback=[], plan_approved=not review_plan,
        postings=[], searches=[], fetch_rounds=0, notes=[], skill_batches=[], analysis=None, brief=None,
    )
