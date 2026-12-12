"""Wires the nodes into a LangGraph StateGraph. All routing decisions live here."""

from typing import Literal

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.graph import END, START, StateGraph

from scout import schemas
from scout.config import MAX_FETCH_ROUNDS
from scout.nodes import (analyse_market, assess_request, broaden, clarify, fetch_postings, plan_search,
                         write_brief)
from scout.state import ScoutState

# Our own Pydantic types stored in state; the checkpointer restores only types listed here.
_STATE_TYPES = [schemas.RoleSpec, schemas.SearchPlan, schemas.MarketBrief, schemas.Insight, schemas.Recommendations,
                schemas.SalaryBand, schemas.HiringOutlook, schemas.RunNotes, schemas.QA]
_SERDE = JsonPlusSerializer(allowed_msgpack_modules=[(t.__module__, t.__name__) for t in _STATE_TYPES])


def route_after_assess(state: ScoutState) -> Literal["clarify", "plan_search"]:
    """Decision 1: is the request clear? If not, pause and ask."""
    return "plan_search" if state["is_clear"] else "clarify"


def route_after_plan(state: ScoutState) -> Literal["fetch_postings", "analyse_market"]:
    """No jobs data for the country: skip searching rather than search the wrong market."""
    return "fetch_postings" if state["plan"].country else "analyse_market"


def route_after_fetch(state: ScoutState) -> Literal["broaden", "analyse_market"]:
    """Decision 2: enough relevant postings? If not, broaden, at most twice; then go on with what we have."""
    if len(state["postings"]) >= state["plan"].target_postings or state["fetch_rounds"] >= MAX_FETCH_ROUNDS:
        return "analyse_market"
    return "broaden"


def build_graph(checkpointer=None):
    g = StateGraph(ScoutState)
    g.add_node("assess_request", assess_request)
    g.add_node("clarify", clarify)
    g.add_node("plan_search", plan_search)
    g.add_node("fetch_postings", fetch_postings)
    g.add_node("broaden", broaden)
    g.add_node("analyse_market", analyse_market)
    g.add_node("write_brief", write_brief)

    g.add_edge(START, "assess_request")
    g.add_conditional_edges("assess_request", route_after_assess)
    # Answers go back through assess_request, so a vague answer can be caught and asked again.
    g.add_edge("clarify", "assess_request")
    g.add_conditional_edges("plan_search", route_after_plan)
    g.add_conditional_edges("fetch_postings", route_after_fetch)
    g.add_edge("broaden", "fetch_postings")
    g.add_edge("analyse_market", "write_brief")
    g.add_edge("write_brief", END)

    # The checkpointer saves state after every node; that is what lets a paused run resume.
    return g.compile(checkpointer=checkpointer or InMemorySaver(serde=_SERDE))
