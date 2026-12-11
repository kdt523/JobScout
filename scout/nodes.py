"""Graph nodes. Each takes the state and returns only the fields it changes."""

from langgraph.types import interrupt

from scout import llm, prompts
from scout.config import MAX_CLARIFY_ROUNDS, MAX_QUESTIONS
from scout.schemas import Assessment, SearchPlan
from scout.state import ScoutState


def assess_request(state: ScoutState) -> dict:
    """Normalise the request and decide whether it is clear enough to search."""
    can_ask = state["clarify_rounds"] < MAX_CLARIFY_ROUNDS
    result = llm.structured(
        Assessment,
        prompts.ASSESS_SYSTEM,
        prompts.assess_user(state["request"], state["clarifications"], can_ask),
    )
    questions = result.questions[:MAX_QUESTIONS] if can_ask and not result.is_clear else []
    return {
        "spec": result.spec,
        # Unclear but nothing to ask counts as clear: proceed on the stated assumptions.
        "is_clear": result.is_clear or not questions,
        "questions": questions,
        "assumptions": result.assumptions,
    }


def clarify(state: ScoutState) -> dict:
    """Pause and wait for the user's answers.

    On resume LangGraph re-runs this node from the top, and interrupt() returns the
    resume value. So nothing with a side effect may run before interrupt().
    """
    answers = interrupt({"questions": state["questions"]})
    if isinstance(answers, str):
        answers = [answers]
    pairs = zip(state["questions"], list(answers) + [""] * len(state["questions"]))
    return {
        "clarifications": [{"question": q, "answer": (a or "").strip() or "(no answer)"} for q, a in pairs],
        "clarify_rounds": state["clarify_rounds"] + 1,
        "questions": [],
    }


def plan_search(state: ScoutState) -> dict:
    """Turn the spec into concrete jobs-API search parameters."""
    plan = llm.structured(SearchPlan, prompts.PLAN_SYSTEM, prompts.plan_user(state["spec"].model_dump_json()))
    plan.titles = plan.titles[:4] or [state["spec"].role]
    plan.max_days_old = min(max(plan.max_days_old, 7), 60)
    return {"plan": plan}
