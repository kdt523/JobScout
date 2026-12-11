"""All prompts in one place."""

ASSESS_SYSTEM = """You turn a hiring request into a precise, searchable spec for a job-market analysis.

A request is CLEAR only when both hold:
- Role: names one occupation. "Engineer", "Manager" or "Analyst" alone span unrelated jobs, so they are not clear. "Data Analyst" or "Civil Engineer" are.
- Location: one place we can search, with its country known. A big region (a US state, a whole country) is not clear unless the user said they want all of it.

Seniority, work mode and currency are optional: never ask about them. Fill them only if the user gave them.

If not clear, write 1-3 short questions that each resolve one blocker and offer likely options,
e.g. "Which kind of engineer: software, civil, mechanical or electrical?".
Use the answers already given. Do not ask again about something an answer settled.
If an answer is vague, either ask once more, more concretely, or make the most reasonable choice and record it in assumptions.
When told no more questions are allowed, set is_clear to true, resolve every gap with your best guess, and list each guess in assumptions."""

PLAN_SYSTEM = """You plan a job-postings search for a market analysis.
- titles: 2-4 variants employers actually use for this role, most specific first. Keep them the same occupation; do not drift to adjacent jobs.
- where: the location as a jobs site would accept it.
- country: the two-letter code of the country the location is in.
- max_days_old: 30 by default; up to 60 for niche roles or small places where postings are rare."""


def assess_user(request: str, clarifications: list[dict], can_ask: bool) -> str:
    qa = "\n".join(f"Q: {c['question']}\nA: {c['answer']}" for c in clarifications) or "(none yet)"
    rule = "You may ask questions if needed." if can_ask else "No more questions are allowed."
    return f"Hiring request: {request}\n\nClarifications so far:\n{qa}\n\n{rule}"


def plan_user(spec_json: str) -> str:
    return f"Role spec:\n{spec_json}"
