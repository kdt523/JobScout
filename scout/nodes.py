"""Graph nodes. Each takes the state and returns only the fields it changes."""

from collections import Counter
from datetime import date

from langgraph.runtime import Runtime
from langgraph.types import Send, interrupt

from scout import brief, llm, memory, prompts
from scout.analysis import HOURS_PER_YEAR, compensation, count_skills, demand, is_relevant, merge_new
from scout.config import (MAX_CALLS_PER_ROUND, MAX_CLARIFY_ROUNDS, MAX_FETCH_ROUNDS, MAX_PLAN_EDITS,
                          MAX_QUESTIONS, SKILL_BATCH_SIZE,
                          TARGET_POSTINGS)
from scout.schemas import Assessment, BriefDraft, SearchPlan, SkillExtraction
from scout.state import Analysis, ScoutState, SearchLog, SkillBatch, SkillJob
from scout.tools import Posting, search_jobs


def assess_request(state: ScoutState, runtime: Runtime[memory.Context]) -> dict:
    """Normalise the request and decide whether it is clear enough to search.

    Preferences the user stated are saved to the Store; saved ones fill what this request leaves out.
    """
    can_ask = state["clarify_rounds"] < MAX_CLARIFY_ROUNDS
    result = llm.structured(
        Assessment,
        prompts.ASSESS_SYSTEM,
        prompts.assess_user(state["request"], state["clarifications"], can_ask),
    )
    questions = result.questions[:MAX_QUESTIONS] if can_ask and not result.is_clear else []
    user = runtime.context.user_id if runtime.context else "default"
    spec, used = memory.apply_saved(result.spec, memory.recall(runtime.store, user))
    memory.remember(runtime.store, user, result.spec)  # only what was stated, never what was filled in
    return {
        "spec": spec,
        # Unclear but nothing to ask counts as clear: proceed on the stated assumptions.
        "is_clear": result.is_clear or not questions,
        "questions": questions,
        "assumptions": result.assumptions + used,
    }


def clarify(state: ScoutState) -> dict:
    """Pause and wait for the user's answers.

    On resume LangGraph re-runs this node from the top, and interrupt() returns the
    resume value. So nothing with a side effect may run before interrupt().
    """
    answers = interrupt({"questions": state["questions"]})
    if isinstance(answers, str):
        answers = [answers]
    elif isinstance(answers, dict):  # e.g. from a form: {question: answer}
        answers = [answers.get(q, "") for q in state["questions"]]
    pairs = zip(state["questions"], list(answers) + [""] * len(state["questions"]))
    return {
        "clarifications": [{"question": q, "answer": (a or "").strip() or "(no answer)"} for q, a in pairs],
        "clarify_rounds": state["clarify_rounds"] + 1,
        "questions": [],
    }


def plan_search(state: ScoutState) -> dict:
    """Turn the spec into concrete jobs-API search parameters."""
    previous = state["plan"].model_dump_json() if state["plan"] else None
    plan = llm.structured(SearchPlan, prompts.PLAN_SYSTEM,
                          prompts.plan_user(state["spec"].model_dump_json(), previous, state["plan_feedback"]))
    plan.titles = plan.titles[:4] or [state["spec"].role]
    plan.max_days_old = min(max(plan.max_days_old, 7), 60)
    plan.target_postings = min(max(plan.target_postings, TARGET_POSTINGS[0]), TARGET_POSTINGS[1])
    notes = [] if plan.country else [f"Adzuna has no job data for {state['spec'].location}, so no search was made."]
    return {"plan": plan, "notes": notes}


APPROVE = {"", "y", "yes", "ok", "okay", "approve", "approved", "go", "looks good"}


def review_plan(state: ScoutState) -> dict:
    """Pause so the user can approve the search plan, or say what to change, before any API call.

    Like clarify, nothing with a side effect runs before interrupt(): the node re-runs on resume.
    """
    reply = interrupt({"plan": state["plan"].model_dump()})
    text = "" if reply is True else str(reply or "").strip()
    if text.lower().rstrip(".!") in APPROVE:
        return {"plan_approved": True, "notes": ["The user approved the search plan."]}
    last = len(state["plan_feedback"]) + 1 >= MAX_PLAN_EDITS  # the re-plan is then used without another review
    note = f"The user changed the search plan: {text}" + ("; the revised plan was used without another review"
                                                           if last else "")
    return {"plan_feedback": [text], "notes": [note]}


def fetch_postings(state: ScoutState) -> dict:
    """One search round: the model picks the search_jobs calls, code runs them within the call budget."""
    plan, round_ = state["plan"], state["fetch_rounds"] + 1
    calls = llm.tool_calls(
        [search_jobs],
        prompts.FETCH_SYSTEM.format(max_calls=MAX_CALLS_PER_ROUND),
        prompts.fetch_user(plan.model_dump_json(), state["searches"], len(state["postings"]), plan.target_postings, round_),
    )
    done = [s["args"] for s in state["searches"]]
    args_list = []  # the date range is the plan's, not the model's: a call that leaves it out would get the tool default
    for c in calls:
        args = {**c["args"], "max_days_old": plan.max_days_old}
        if c["name"] == "search_jobs" and args not in done and args not in args_list:
            args_list.append(args)
    if not args_list and round_ == 1:  # the model made no usable call: fall back to the plan itself
        args_list = [{"title": plan.titles[0], "where": plan.where, "country": plan.country,
                      "max_days_old": plan.max_days_old}]

    found, searches, notes = [], [], []
    for args in args_list[:MAX_CALLS_PER_ROUND]:
        if len(state["postings"]) + len(found) >= plan.target_postings:
            break  # enough already: do not spend another API call
        log = SearchLog(args=args, returned=0, added=0, off_role={}, total=None, from_cache=False, error=None)
        try:
            result = search_jobs.invoke(args)
            new = merge_new(state["postings"] + found, result["postings"], plan.titles)
            found += new
            log.update(returned=len(result["postings"]), added=len(new), total=result["total"],
                       from_cache=result["from_cache"],
                       off_role={p["id"]: p["title"] for p in result["postings"] if not is_relevant(p["title"], plan.titles)})
        except Exception as e:  # API down, rate-limited or bad args: record it and carry on
            log["error"] = f"{type(e).__name__}: {e}"[:200]
            notes.append(f"Search {args} failed: {log['error']}")
        searches.append(log)

    have = len(state["postings"]) + len(found)
    if have < plan.target_postings and round_ >= MAX_FETCH_ROUNDS:
        notes.append(f"{have} relevant postings found after {MAX_FETCH_ROUNDS - 1} broadenings"
                     + ("; findings are based on this smaller sample." if have else "."))
    return {"postings": found, "searches": searches, "fetch_rounds": round_, "notes": notes}


def analyse_market(state: ScoutState) -> dict:
    """Join point after the parallel skill batches. Demand, pay and skill counts are all computed in Python."""
    postings, plan = state["postings"], state["plan"]
    batches = sorted(state["skill_batches"], key=lambda b: b["start"])  # parallel results arrive in any order
    skills = [s for b in batches for s in b["skills"]]
    notes = [f"Skill extraction failed for postings {b['start'] + 1}-{b['start'] + len(b['skills'])}: "
             f"{b['error']}; skills are based on the rest." for b in batches if b["error"]]
    market_total = max((s["total"] or 0 for s in state["searches"]), default=0) or None
    pay = compensation(postings, plan.country)

    wanted = state["spec"].currency
    if pay["disclosed"] and wanted and wanted.upper() != pay["currency"]:
        notes.append(f"Pay is reported in {pay['currency']}, the currency of the postings; "
                     f"no conversion to {wanted} was made.")
    if pay["hourly_converted"]:
        notes.append(f"{pay['hourly_converted']} hourly pay figures were annualised at {HOURS_PER_YEAR} hours a year.")
    near = Counter({i: t for s in state["searches"] for i, t in s["off_role"].items()}.values())  # one per ad
    if len(postings) < plan.target_postings and near:  # thin results: show what the market posts instead
        titles = ", ".join(f"{t} ({n})" for t, n in near.most_common(5))
        notes.append(f"The searches also returned {sum(near.values())} ads under other titles, left out as "
                     f"different roles. Most common: {titles}.")
    if state["spec"].work_mode:
        notes.append(f"The jobs API cannot filter by work mode, so postings are not limited to {state['spec'].work_mode} roles.")

    analysis = Analysis(
        demand=demand(postings, date.today(), market_total),
        pay=pay,
        skills=count_skills(skills),
        skills_extracted=sum(1 for s in skills if s),
    )
    return {"analysis": analysis, "notes": notes}


def write_brief(state: ScoutState) -> dict:
    """Assemble the brief: insights from code, summary and outlook from the model, checked against the evidence."""
    insights = brief.build_insights(state)
    evidence = brief.evidence_text(state, insights)
    notes = []
    if not state["postings"]:
        draft = brief.fallback_draft(state)  # nothing to judge: say so plainly
    else:
        try:
            draft = llm.structured(BriefDraft, prompts.BRIEF_SYSTEM, evidence)
        except Exception as e:
            draft = brief.fallback_draft(state)
            notes.append(f"Brief text generation failed ({type(e).__name__}); code-written text is used.")
    return {"brief": brief.assemble(state, insights, draft, evidence, notes)}


def skill_jobs(postings: list[Posting]) -> list[Send]:
    """One Send per batch of SKILL_BATCH_SIZE postings, so batches are extracted in parallel."""
    return [Send("extract_skills", SkillJob(start=s, postings=postings[s:s + SKILL_BATCH_SIZE]))
            for s in range(0, len(postings), SKILL_BATCH_SIZE)]


def extract_skills(job: SkillJob) -> dict:
    """Skills for one batch. Batches merge exactly: the model lists skills per posting, Python does the counting."""
    batch = job["postings"]
    skills: list[list[str]] = [[] for _ in batch]
    try:
        result = llm.structured(SkillExtraction, prompts.SKILLS_SYSTEM, prompts.skills_user(batch))
    except Exception as e:
        return {"skill_batches": [SkillBatch(start=job["start"], skills=skills, error=type(e).__name__)]}
    for item in result.postings:
        if 0 <= item.i < len(batch):  # ignore numbers the model invented
            skills[item.i] = item.skills
    return {"skill_batches": [SkillBatch(start=job["start"], skills=skills, error=None)]}


def broaden(state: ScoutState) -> dict:
    """Too few postings: allow older ads, unless the user edited the plan (their date range stands).
    The next fetch round also widens titles and area."""
    plan, days = state["plan"], state["plan"].max_days_old
    if not state["plan_feedback"]:
        plan = plan.model_copy(update={"max_days_old": 60})
    how = (f"allowed ads up to {plan.max_days_old} days old" if plan.max_days_old != days
           else f"kept the last {days} days")
    return {"plan": plan, "notes": [f"Round {state['fetch_rounds']}: {len(state['postings'])} relevant postings "
                                    f"so far (wanted {plan.target_postings}); broadened the search ({how})."]}
