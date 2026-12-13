"""The web UI, driven in-process with AppTest: fake model and jobs API, a temporary preferences store."""

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from scout import memory
from test_graph import assessment, fake_world


@pytest.fixture
def app(monkeypatch, tmp_path):
    monkeypatch.setattr(memory, "STORE_PATH", tmp_path / "prefs.db")
    st.cache_resource.clear()  # the app caches its store; start each test with a fresh one
    yield lambda: AppTest.from_file("../streamlit_app.py", default_timeout=60).run()
    st.cache_resource.clear()


def brief_shown(at) -> bool:
    return any("# Talent market brief" in m.value for m in at.markdown)


def test_clear_request_shows_plan_then_brief(monkeypatch, app):
    _, search = fake_world(monkeypatch, [assessment(True)])
    at = app()
    at.chat_input[0].set_value("Data Analyst, Bangalore").run()
    assert not at.exception and search.calls == []  # waiting for plan approval, nothing searched yet
    assert "Data Analyst" in at.table[0].value.to_string()

    at.form_submit_button[0].click().run()  # empty box: approve
    assert not at.exception and len(search.calls) == 1 and brief_shown(at)
    assert len(at.get("download_button")) == 3


def test_ambiguous_request_asks_then_continues(monkeypatch, app):
    fake_world(monkeypatch, [assessment(False, ["Which engineer?", "Which city?"]), assessment(True)])
    at = app()
    at.toggle[0].set_value(False)  # skip plan review for this one
    at.chat_input[0].set_value("Engineer, Texas").run()
    assert [t.label for t in at.text_input if t.label.startswith("Which")] == ["Which engineer?", "Which city?"]

    at.text_input(key="pause_2_0").set_value("Software")
    at.text_input(key="pause_2_1").set_value("Austin")
    at.form_submit_button[0].click().run()
    assert not at.exception and brief_shown(at)
    assert any("Which city? → **Austin**" in m.value for m in at.markdown)


def test_plan_change_is_sent_back(monkeypatch, app):
    seen, search = fake_world(monkeypatch, [assessment(True)])
    at = app()
    at.chat_input[0].set_value("Data Analyst, Bangalore").run()
    at.text_input(key="pause_2_change").set_value("also search BI Analyst")
    at.form_submit_button[0].click().run()  # a typed change revises the plan
    assert not at.exception and search.calls == [] and at.table  # shown again for approval
    assert any("- also search BI Analyst" in u for u in seen)
