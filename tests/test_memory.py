"""Long-term memory: preferences saved in a LangGraph Store and reused in later runs."""

import uuid

from scout import memory
from scout.graph import build_graph
from scout.memory import Context
from scout.schemas import Assessment, RoleSpec
from scout.state import initial_state
from test_graph import fake_world


def clear(currency=None, work_mode=None):
    spec = RoleSpec(role="Data Analyst", location="Bangalore", currency=currency, work_mode=work_mode)
    return Assessment(spec=spec, is_clear=True, questions=[], assumptions=[])


def run(graph, user="kd"):
    config = {"configurable": {"thread_id": str(uuid.uuid4())}}  # a new thread, as in a new run
    return graph.invoke(initial_state("Data Analyst, Bangalore"), config, context=Context(user_id=user))


def test_stated_preference_fills_a_later_request(monkeypatch, tmp_path):
    fake_world(monkeypatch, [clear(currency="USD", work_mode="remote"), clear(), clear()])
    run(build_graph(store=memory.open_store(tmp_path / "p.db")))

    graph = build_graph(store=memory.open_store(tmp_path / "p.db"))  # reopened from disk: a later CLI run
    later = run(graph)
    assert later["spec"].currency == "USD" and later["spec"].work_mode == "remote"
    assert any("saved preference" in a and "USD" in a for a in later["brief"].run_notes.assumptions)
    assert run(graph, user="someone-else")["spec"].currency is None  # preferences are per user


def test_filled_values_are_not_saved_as_stated_and_new_ones_win(tmp_path):
    store = memory.open_store(tmp_path / "p.db")
    memory.remember(store, "kd", RoleSpec(role="x", location="y", currency="USD", work_mode="remote"))
    memory.remember(store, "kd", RoleSpec(role="x", location="y", currency="INR"))  # work mode not restated
    assert memory.recall(store, "kd") == {"currency": "INR", "work_mode": "remote"}

    spec, notes = memory.apply_saved(RoleSpec(role="x", location="y", currency="GBP"), memory.recall(store, "kd"))
    assert spec.currency == "GBP" and spec.work_mode == "remote" and len(notes) == 1  # the request's own value wins


def test_graph_runs_without_a_store(monkeypatch):
    fake_world(monkeypatch, [clear(currency="USD")])
    result = build_graph().invoke(initial_state("x"), {"configurable": {"thread_id": "t"}})
    assert result["spec"].currency == "USD"
