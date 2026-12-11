"""Graph routing and pause/resume, run offline with a scripted fake model."""

import uuid

import pytest
from langgraph.types import Command

from scout import llm
from scout.graph import build_graph
from scout.schemas import Assessment, RoleSpec, SearchPlan
from scout.state import initial_state

PLAN = SearchPlan(titles=["Data Analyst"], where="Bangalore", country="in", max_days_old=30)


def fake_llm(monkeypatch, assessments: list[Assessment]):
    """Return the scripted assessments in order; record every prompt the model would see."""
    seen = []

    def structured(schema, system, user):
        seen.append(user)
        return assessments.pop(0) if schema is Assessment else PLAN

    monkeypatch.setattr(llm, "structured", structured)
    return seen


def assessment(clear: bool, questions=(), assumptions=()):
    spec = RoleSpec(role="Software Engineer" if clear else "Engineer", location="Austin, Texas")
    return Assessment(spec=spec, is_clear=clear, questions=list(questions), assumptions=list(assumptions))


def run(request):
    graph, config = build_graph(), {"configurable": {"thread_id": str(uuid.uuid4())}}
    return graph, config, graph.invoke(initial_state(request), config)


def test_clear_request_skips_pause(monkeypatch):
    fake_llm(monkeypatch, [assessment(True)])
    _, _, result = run("Data Analyst, Bangalore")
    assert "__interrupt__" not in result
    assert result["clarify_rounds"] == 0 and result["plan"] == PLAN


def test_ambiguous_request_pauses_and_resumes_with_answers(monkeypatch):
    seen = fake_llm(monkeypatch, [assessment(False, ["Which engineer?", "Which city?"]), assessment(True)])
    graph, config, result = run("Engineer, Texas")

    assert result["__interrupt__"][0].value == {"questions": ["Which engineer?", "Which city?"]}
    result = graph.invoke(Command(resume=["Software", "Austin"]), config)

    assert "__interrupt__" not in result
    assert result["clarifications"] == [
        {"question": "Which engineer?", "answer": "Software"},
        {"question": "Which city?", "answer": "Austin"},
    ]
    assert "A: Software" in seen[1]  # the answers reached the model on the second pass


def test_vague_answers_stop_after_max_rounds(monkeypatch):
    vague = assessment(False, ["Which engineer?"])
    final = assessment(False, assumptions=["Assumed software engineer"])
    seen = fake_llm(monkeypatch, [vague, vague, final])
    graph, config, result = run("Engineer")

    for _ in range(2):
        assert "__interrupt__" in result
        result = graph.invoke(Command(resume=["dunno"]), config)

    assert "__interrupt__" not in result
    assert result["clarify_rounds"] == 2
    assert "No more questions are allowed." in seen[-2]  # the last assess call, before plan
    assert result["assumptions"] == ["Assumed software engineer"]


@pytest.mark.parametrize("resume", ["", [], "just one string"])
def test_odd_resume_values_do_not_crash(monkeypatch, resume):
    fake_llm(monkeypatch, [assessment(False, ["Q1?", "Q2?"]), assessment(True)])
    graph, config, _ = run("Engineer")
    result = graph.invoke(Command(resume=resume), config)
    answers = [c["answer"] for c in result["clarifications"]]
    assert len(answers) == 2 and answers[1] == "(no answer)"
