"""Wires the nodes into a LangGraph StateGraph. All routing decisions live here."""

from typing import Literal

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph

from scout.nodes import assess_request, clarify, plan_search
from scout.state import ScoutState


def route_after_assess(state: ScoutState) -> Literal["clarify", "plan_search"]:
    """Decision 1: is the request clear? If not, pause and ask."""
    return "plan_search" if state["is_clear"] else "clarify"


def build_graph(checkpointer=None):
    g = StateGraph(ScoutState)
    g.add_node("assess_request", assess_request)
    g.add_node("clarify", clarify)
    g.add_node("plan_search", plan_search)

    g.add_edge(START, "assess_request")
    g.add_conditional_edges("assess_request", route_after_assess)
    # Answers go back through assess_request, so a vague answer can be caught and asked again.
    g.add_edge("clarify", "assess_request")
    g.add_edge("plan_search", END)

    # The checkpointer saves state after every node; that is what lets a paused run resume.
    return g.compile(checkpointer=checkpointer or InMemorySaver())
