"""Wires the nodes into a LangGraph StateGraph. All routing decisions live here."""

from typing import Literal

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.graph import END, START, StateGraph
from langgraph.types import Send

from scout import schemas
from scout.memory import Context
from scout.config import MAX_FETCH_ROUNDS, MAX_PLAN_EDITS
from scout.nodes import (analyse_market, assess_request, broaden, clarify, extract_skills, fetch_postings,
                         plan_search, review_plan, skill_jobs, write_brief)
from scout.state import ScoutState

# Our own Pydantic types stored in state; the checkpointer restores only types listed here.
_STATE_TYPES = [schemas.RoleSpec, schemas.SearchPlan, schemas.MarketBrief, schemas.Insight, schemas.Recommendations,
                schemas.SalaryBand, schemas.HiringOutlook, schemas.RunNotes, schemas.QA]
_SERDE = JsonPlusSerializer(allowed_msgpack_modules=[(t.__module__, t.__name__) for t in _STATE_TYPES])


def route_after_assess(state: ScoutState) -> Literal["clarify", "plan_search"]:
    """Decision 1: is the request clear? If not, pause and ask."""
    return "plan_search" if state["is_clear"] else "clarify"


def route_after_plan(state: ScoutState) -> Literal["review_plan", "fetch_postings", "analyse_market"]:
    """No jobs data for the country: skip searching rather than search the wrong market.
    Otherwise, if asked to, let the user approve the plan first (until the edit limit is used)."""
    if not state["plan"].country:
        return "analyse_market"
    if state["plan_approved"] or len(state["plan_feedback"]) >= MAX_PLAN_EDITS:
        return "fetch_postings"
    return "review_plan"


def route_after_review(state: ScoutState) -> Literal["fetch_postings", "plan_search"]:
    """Approved: search. Changes asked for: re-plan with them."""
    return "fetch_postings" if state["plan_approved"] else "plan_search"


def route_after_fetch(state: ScoutState) -> Literal["broaden", "analyse_market"] | list[Send]:
    """Decision 2: enough relevant postings? If not, broaden, at most twice; then go on with what we have,
    fanning the postings out to parallel skill batches."""
    if len(state["postings"]) < state["plan"].target_postings and state["fetch_rounds"] < MAX_FETCH_ROUNDS:
        return "broaden"
    return skill_jobs(state["postings"]) or "analyse_market"  # no postings: nothing to extract


def build_graph(checkpointer=None, store=None):
    g = StateGraph(ScoutState, context_schema=Context)
    g.add_node("assess_request", assess_request)
    g.add_node("clarify", clarify)
    g.add_node("plan_search", plan_search)
    g.add_node("review_plan", review_plan)
    g.add_node("fetch_postings", fetch_postings)
    g.add_node("broaden", broaden)
    g.add_node("extract_skills", extract_skills)
    g.add_node("analyse_market", analyse_market)
    g.add_node("write_brief", write_brief)

    g.add_edge(START, "assess_request")
    g.add_conditional_edges("assess_request", route_after_assess)
    # Answers go back through assess_request, so a vague answer can be caught and asked again.
    g.add_edge("clarify", "assess_request")
    g.add_conditional_edges("plan_search", route_after_plan)
    g.add_conditional_edges("review_plan", route_after_review)
    g.add_conditional_edges("fetch_postings", route_after_fetch, ["broaden", "extract_skills", "analyse_market"])
    g.add_edge("broaden", "fetch_postings")
    g.add_edge("extract_skills", "analyse_market")  # waits for every parallel batch
    g.add_edge("analyse_market", "write_brief")
    g.add_edge("write_brief", END)

    # The checkpointer saves state after every node; that is what lets a paused run resume.
    # The store keeps long-term memory (saved preferences) across threads and runs.
    return g.compile(checkpointer=checkpointer or InMemorySaver(serde=_SERDE), store=store)
