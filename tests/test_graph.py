"""Graph routing, pause/resume and the fetch loop, run offline: fake model, fake jobs API."""

import re
import uuid

import pytest
from langgraph.types import Command

from scout import llm, nodes
from scout.config import MAX_FETCH_ROUNDS
from scout.graph import build_graph
from scout.schemas import Assessment, BriefDraft, PostingSkills, RoleSpec, SearchPlan, SkillExtraction
from scout.state import initial_state

MIN_POSTINGS = 30
PLAN = SearchPlan(titles=["Data Analyst"], where="Bangalore", country="in", max_days_old=30,
                  target_postings=MIN_POSTINGS)


def posting(i: int, title="Data Analyst"):
    return {"id": str(i), "title": title, "company": f"Co{i}", "location": "Bangalore", "created": "2026-12-01",
            "salary_min": None, "salary_max": None, "salary_is_predicted": False, "contract_time": None,
            "description": "", "url": ""}


class FakeSearch:
    """Stands in for the Adzuna tool. Each call returns the next scripted batch (or raises it)."""

    def __init__(self, batches):
        self.batches, self.calls = list(batches), []

    def invoke(self, args):
        self.calls.append(args)
        batch = self.batches.pop(0) if self.batches else []
        if isinstance(batch, Exception):
            raise batch
        return {"postings": batch, "total": len(batch), "from_cache": False}


DRAFT = BriefDraft(summary="A steady market.", job_title="Data Analyst", outlook="Competitive",
                   outlook_reason="Many employers are hiring.")


def fake_world(monkeypatch, assessments, batches=None, calls_per_round=1, skills_fail=False, draft=DRAFT,
               plan=PLAN):
    """Script the model and the jobs API. Returns (prompts the model saw, the fake search tool)."""
    seen = []
    round_no = iter(range(1, 100))

    def structured(schema, system, user):
        seen.append(user)
        if schema is Assessment:
            return assessments.pop(0)
        if schema is SkillExtraction:  # every posting asks for SQL; even-numbered ones also Python
            if skills_fail:
                raise ValueError("malformed output")
            numbers = [int(n) for n in re.findall(r"^\[(\d+)\]", user, re.M)]
            return SkillExtraction(postings=[PostingSkills(i=i, skills=["SQL"] + ["Python"] * (i % 2 == 0))
                                             for i in numbers])
        if schema is BriefDraft:
            if isinstance(draft, Exception):
                raise draft
            return draft
        return plan

    def tool_calls(tools, system, user):
        r = next(round_no)
        return [{"name": "search_jobs", "args": {"title": "Data Analyst", "where": f"place{r}-{k}", "country": "in"}}
                for k in range(calls_per_round)]

    search = FakeSearch(batches if batches is not None else [[posting(i) for i in range(MIN_POSTINGS)]])
    monkeypatch.setattr(llm, "structured", structured)
    monkeypatch.setattr(llm, "tool_calls", tool_calls)
    monkeypatch.setattr(nodes, "search_jobs", search)
    return seen, search


def assessment(clear: bool, questions=(), assumptions=()):
    spec = RoleSpec(role="Software Engineer" if clear else "Engineer", location="Austin, Texas")
    return Assessment(spec=spec, is_clear=clear, questions=list(questions), assumptions=list(assumptions))


def run(request):
    graph, config = build_graph(), {"configurable": {"thread_id": str(uuid.uuid4())}}
    return graph, config, graph.invoke(initial_state(request), config)


# --- Decision 1: clarify or skip ---

def test_clear_request_skips_pause(monkeypatch):
    fake_world(monkeypatch, [assessment(True)])
    _, _, result = run("Data Analyst, Bangalore")
    assert "__interrupt__" not in result
    assert result["clarify_rounds"] == 0 and result["plan"] == PLAN


def test_ambiguous_request_pauses_and_resumes_with_answers(monkeypatch):
    seen, _ = fake_world(monkeypatch, [assessment(False, ["Which engineer?", "Which city?"]), assessment(True)])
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
    seen, _ = fake_world(monkeypatch, [vague, vague, final])
    graph, config, result = run("Engineer")

    for _ in range(2):
        assert "__interrupt__" in result
        result = graph.invoke(Command(resume=["dunno"]), config)

    assert "__interrupt__" not in result
    assert result["clarify_rounds"] == 2
    last_assess = [u for u in seen if u.startswith("Hiring request:")][-1]
    assert "No more questions are allowed." in last_assess
    assert result["assumptions"] == ["Assumed software engineer"]


def test_resume_as_question_answer_dict(monkeypatch):
    fake_world(monkeypatch, [assessment(False, ["Q1?", "Q2?"]), assessment(True)])
    graph, config, _ = run("Engineer")
    result = graph.invoke(Command(resume={"Q2?": "Austin"}), config)
    assert [c["answer"] for c in result["clarifications"]] == ["(no answer)", "Austin"]


@pytest.mark.parametrize("resume", ["", [], "just one string"])
def test_odd_resume_values_do_not_crash(monkeypatch, resume):
    fake_world(monkeypatch, [assessment(False, ["Q1?", "Q2?"]), assessment(True)])
    graph, config, _ = run("Engineer")
    result = graph.invoke(Command(resume=resume), config)
    answers = [c["answer"] for c in result["clarifications"]]
    assert len(answers) == 2 and answers[1] == "(no answer)"


# --- Decision 2: enough postings or broaden ---

def test_enough_postings_stops_after_one_round(monkeypatch):
    _, search = fake_world(monkeypatch, [assessment(True)])
    _, _, result = run("Data Analyst, Bangalore")
    assert result["fetch_rounds"] == 1 and len(search.calls) == 1
    assert len(result["postings"]) == MIN_POSTINGS


def test_too_few_postings_broadens_at_most_twice(monkeypatch):
    few = [[posting(1)], [posting(2)], [posting(3)], [posting(4)]]
    _, search = fake_world(monkeypatch, [assessment(True)], batches=few)
    _, _, result = run("Data Analyst, Bangalore")

    assert result["fetch_rounds"] == MAX_FETCH_ROUNDS and len(search.calls) == MAX_FETCH_ROUNDS
    assert len(result["postings"]) == 3
    assert result["plan"].max_days_old == 60  # broaden widened the date range
    assert "3 relevant postings found after 2 broadenings; findings are based on" in result["notes"][-1]


def test_thin_results_name_the_titles_left_out(monkeypatch):
    mixed = [posting(1), posting(2, "Marine Consultant"), posting(3, "Marine Consultant"), posting(4, "Zoologist")]
    fake_world(monkeypatch, [assessment(True)], batches=[mixed, mixed])  # the same ads found by two searches
    _, _, result = run("Data Analyst, Bangalore")
    b = result["brief"]
    assert len(result["postings"]) == 1
    assert any("3 ads under other titles" in n and "Marine Consultant (2), Zoologist (1)" in n for n in b.run_notes.notes)
    assert b.run_notes.searches[0] == "Data Analyst in place1-0 (in, last 30 days): 4 returned, 1 kept"


def test_api_error_is_recorded_not_raised(monkeypatch):
    batches = [TimeoutError("adzuna timed out"), [posting(i) for i in range(MIN_POSTINGS)]]
    _, _, result = run_with(monkeypatch, batches)
    assert result["searches"][0]["error"].startswith("TimeoutError")
    assert any("failed" in n for n in result["notes"])
    assert len(result["postings"]) == MIN_POSTINGS  # the next round still recovered


def test_irrelevant_and_duplicate_postings_are_dropped(monkeypatch):
    batch = [posting(1), posting(1), posting(2, "Data Engineer"), posting(3, "Senior Data Analyst")]
    _, _, result = run_with(monkeypatch, [batch, [], []])
    assert [p["id"] for p in result["postings"]] == ["1", "3"]


def test_calls_per_round_are_capped(monkeypatch):
    _, search = fake_world(monkeypatch, [assessment(True)], batches=[[], [], []], calls_per_round=5)
    run("Data Analyst, Bangalore")
    assert len(search.calls) == 2 * MAX_FETCH_ROUNDS  # MAX_CALLS_PER_ROUND per round, though the model asked for 5


def test_stops_calling_once_enough_postings(monkeypatch):
    _, search = fake_world(monkeypatch, [assessment(True)], calls_per_round=2)
    run("Data Analyst, Bangalore")
    assert len(search.calls) == 1  # the first call already met the target; the second was skipped


def run_with(monkeypatch, batches):
    fake_world(monkeypatch, [assessment(True)], batches=batches)
    return run("Data Analyst, Bangalore")


# --- Analysis ---

def test_analysis_counts_skills_from_every_posting(monkeypatch):
    fake_world(monkeypatch, [assessment(True)])
    _, _, result = run("Data Analyst, Bangalore")
    a = result["analysis"]
    assert a["demand"]["postings"] == MIN_POSTINGS and a["skills_extracted"] == MIN_POSTINGS
    assert a["skills"][0] == {"name": "SQL", "postings": MIN_POSTINGS, "share": 1.0}
    assert a["skills"][1] == {"name": "Python", "postings": MIN_POSTINGS // 2, "share": 0.5}
    assert a["pay"]["currency"] == "INR" and a["pay"]["disclosed"] == 0


def test_large_sets_are_split_into_batches_and_merged(monkeypatch):
    monkeypatch.setattr(nodes, "SKILL_BATCH_SIZE", 7)
    seen, _ = fake_world(monkeypatch, [assessment(True)])
    _, _, result = run("Data Analyst, Bangalore")
    skill_calls = [u for u in seen if u.startswith("[0]")]
    assert len(skill_calls) == -(-MIN_POSTINGS // 7)  # ceil(30 / 7) = 5 batches
    # numbering restarts in each batch, yet every posting gets its own skills back
    assert result["analysis"]["skills_extracted"] == MIN_POSTINGS
    assert result["analysis"]["skills"][0]["postings"] == MIN_POSTINGS


def test_failed_skill_extraction_is_noted_not_raised(monkeypatch):
    fake_world(monkeypatch, [assessment(True)], skills_fail=True)
    _, _, result = run("Data Analyst, Bangalore")
    assert result["analysis"]["skills"] == [] and result["analysis"]["demand"]["postings"] == MIN_POSTINGS
    assert any("Skill extraction failed" in n for n in result["notes"])


def test_no_postings_still_produces_an_analysis(monkeypatch):
    fake_world(monkeypatch, [assessment(True)], batches=[[], [], []])
    _, _, result = run("Data Analyst, Bangalore")
    a = result["analysis"]
    assert a["demand"]["postings"] == 0 and a["pay"]["median"] is None and a["skills"] == []


# --- The brief ---

def test_brief_is_assembled_with_code_numbers_and_model_judgment(monkeypatch):
    fake_world(monkeypatch, [assessment(True)])
    _, _, result = run("Data Analyst, Bangalore")
    b = result["brief"]
    assert b.summary == "A steady market." and b.outlook.rating == "Competitive"
    assert b.recommendations.job_title == "Data Analyst" and b.recommendations.top_skills[0] == "SQL"
    assert b.recommendations.salary_band is None  # no posting states pay
    assert {i.dimension for i in b.insights} == {"demand", "pay", "skills"}
    assert b.run_notes.postings_analysed == MIN_POSTINGS and b.run_notes.questions == []


def test_untraceable_numbers_in_model_text_are_replaced(monkeypatch):
    invented = DRAFT.model_copy(update={"summary": "Salaries average 9,999,999 here.",
                                        "outlook_reason": "Demand rose 73% this year."})
    fake_world(monkeypatch, [assessment(True)], draft=invented)
    _, _, result = run("Data Analyst, Bangalore")
    b = result["brief"]
    assert "9,999,999" not in b.summary and "73%" not in b.outlook.reason
    assert sum("figures not found in the data" in n for n in b.run_notes.notes) == 2


def test_brief_survives_model_failure(monkeypatch):
    fake_world(monkeypatch, [assessment(True)], draft=ValueError("malformed output"))
    _, _, result = run("Data Analyst, Bangalore")
    b = result["brief"]
    assert b.insights and b.recommendations.job_title == "Software Engineer"  # falls back to the spec's role
    assert any("Brief text generation failed" in n for n in b.run_notes.notes)


def test_brief_with_no_postings_says_so(monkeypatch):
    fake_world(monkeypatch, [assessment(True)], batches=[[], [], []])
    _, _, result = run("Data Analyst, Bangalore")
    b = result["brief"]
    assert b.insights == [] and "No relevant postings" in b.summary
    assert b.outlook.rating == "Hard to fill"


# --- Edge cases ---

def test_uncovered_country_skips_search_and_says_why(monkeypatch):
    tokyo = PLAN.model_copy(update={"where": "Tokyo", "country": None})
    _, search = fake_world(monkeypatch, [assessment(True)], plan=tokyo)
    _, _, result = run("Data Analyst, Tokyo")
    b = result["brief"]
    assert search.calls == [] and result["searches"] == []
    assert any("no job data" in n for n in b.run_notes.notes)
    assert "No relevant postings" in b.summary


def test_notes_only_when_relevant(monkeypatch):
    spec = RoleSpec(role="Data Analyst", location="Bangalore", currency="USD", work_mode="remote")
    fake_world(monkeypatch, [Assessment(spec=spec, is_clear=True, questions=[], assumptions=[])])
    _, _, result = run("Remote Data Analyst, Bangalore, pay in USD")
    notes = " ".join(result["notes"])
    assert "work mode" in notes
    assert "conversion" not in notes  # no posting states pay, so there is nothing to convert


def test_cli_runner_pauses_then_finishes(monkeypatch, capsys):
    from main import run as cli_run
    fake_world(monkeypatch, [assessment(False, ["Which engineer?"]), assessment(True)])
    graph, config = build_graph(), {"configurable": {"thread_id": str(uuid.uuid4())}}
    assert cli_run(graph, initial_state("Engineer"), config) == {"questions": ["Which engineer?"]}
    assert cli_run(graph, Command(resume=["Software"]), config) is None
    assert graph.get_state(config).values["brief"] and "done: write_brief" in capsys.readouterr().out


def test_plan_target_is_clamped_and_drives_the_stop(monkeypatch):
    tiny = PLAN.model_copy(update={"target_postings": 5})  # below the 20 floor
    _, search = fake_world(monkeypatch, [assessment(True)], plan=tiny,
                           batches=[[posting(i) for i in range(20)]])
    _, _, result = run("Data Analyst, Bangalore")
    assert result["plan"].target_postings == 20
    assert result["fetch_rounds"] == 1 and len(search.calls) == 1  # 20 met the clamped target: no broadening


# --- Plan approval ---

def run_reviewed(request):
    graph, config = build_graph(), {"configurable": {"thread_id": str(uuid.uuid4())}}
    return graph, config, graph.invoke(initial_state(request, review_plan=True), config)


@pytest.mark.parametrize("verdict", ["", "yes", "Looks good!", True])
def test_plan_pause_waits_for_approval_before_any_search(monkeypatch, verdict):
    _, search = fake_world(monkeypatch, [assessment(True)])
    graph, config, result = run_reviewed("Data Analyst, Bangalore")
    assert result["__interrupt__"][0].value == {"plan": PLAN.model_dump()} and search.calls == []
    result = graph.invoke(Command(resume=verdict), config)
    assert "__interrupt__" not in result and len(search.calls) == 1
    assert "The user approved the search plan." in result["brief"].run_notes.notes


def test_plan_changes_go_back_to_the_planner(monkeypatch):
    seen, search = fake_world(monkeypatch, [assessment(True)])
    graph, config, _ = run_reviewed("Data Analyst, Bangalore")
    result = graph.invoke(Command(resume="also search BI Analyst"), config)
    assert "__interrupt__" in result and search.calls == []  # re-planned, shown again
    assert "- also search BI Analyst" in [u for u in seen if u.startswith("Role spec:")][-1]
    result = graph.invoke(Command(resume="yes"), config)
    assert len(search.calls) == 1 and result["plan_feedback"] == ["also search BI Analyst"]


def test_plan_edits_are_capped(monkeypatch):
    _, search = fake_world(monkeypatch, [assessment(True)])
    graph, config, _ = run_reviewed("Data Analyst, Bangalore")
    graph.invoke(Command(resume="change one"), config)
    result = graph.invoke(Command(resume="change two"), config)
    assert "__interrupt__" not in result and len(search.calls) == 1  # second edit's plan used directly
    assert any("without another review" in n for n in result["notes"])


def test_searches_use_the_plans_date_range(monkeypatch):
    fourteen = PLAN.model_copy(update={"max_days_old": 14})
    _, search = fake_world(monkeypatch, [assessment(True)], plan=fourteen)  # the fake model's calls leave it out
    run("Data Analyst, Bangalore")
    assert search.calls[0]["max_days_old"] == 14


def test_broadening_keeps_a_date_range_the_user_set(monkeypatch):
    fourteen = PLAN.model_copy(update={"max_days_old": 14})
    _, search = fake_world(monkeypatch, [assessment(True)], batches=[[posting(1)], [posting(2)], [posting(3)]],
                           plan=fourteen)
    graph, config, _ = run_reviewed("Data Analyst, Bangalore")
    graph.invoke(Command(resume="last 14 days"), config)
    result = graph.invoke(Command(resume="yes"), config)
    assert [c["max_days_old"] for c in search.calls] == [14, 14, 14]
    assert any("kept the last 14 days" in n for n in result["notes"])


def test_skill_batches_run_in_parallel_then_join_once(monkeypatch):
    monkeypatch.setattr(nodes, "SKILL_BATCH_SIZE", 7)
    fake_world(monkeypatch, [assessment(True)])
    graph, config = build_graph(), {"configurable": {"thread_id": str(uuid.uuid4())}}
    steps = [list(u) for u in graph.stream(initial_state("Data Analyst, Bangalore"), config, stream_mode="updates")]
    order = [node for step in steps for node in step]
    assert order.count("extract_skills") == 5 and order.count("analyse_market") == 1
    # every batch finished before the join ran
    assert max(i for i, n in enumerate(order) if n == "extract_skills") < order.index("analyse_market")
    history = [s.next for s in graph.get_state_history(config)]
    assert ("extract_skills",) * 5 in history  # the five batches were scheduled together, in one step
