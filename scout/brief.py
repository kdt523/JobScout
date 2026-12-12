"""Builds the market brief. Every number comes from the analysis; the model only writes the judgment parts.

Insights are sentences filled by code, so their numbers are exact. The model's summary and outlook
reason pass a number guard: any figure not present in the evidence makes us fall back to code text.
"""

import re
from collections import Counter
from datetime import date

from scout.config import CONFIDENCE_DEMAND, CONFIDENCE_PAY, CONFIDENCE_SKILLS, MIN_PAY_FOR_BAND
from scout.schemas import (QA, BriefDraft, Confidence, HiringOutlook, Insight, MarketBrief, Recommendations,
                           RunNotes, SalaryBand)
from scout.state import ScoutState, SearchLog

DATA_CAVEATS = [
    "Pay figures use employer-stated salaries only; Adzuna's estimated salaries are excluded.",
    "Skills come from the description snippets Adzuna provides (about 500 characters), so counts understate demand.",
    "Postings show employer demand only; there is no data on candidate supply, so the outlook is inferred from demand.",
]


def confidence(postings: int, thresholds: tuple[int, int]) -> Confidence:
    high, medium = thresholds
    return "High" if postings >= high else "Medium" if postings >= medium else "Low"


def money(value: float, currency: str) -> str:
    return f"{currency} {value:,.0f}"


def pct(part: int, whole: int) -> str:
    return f"{round(100 * part / whole)}%" if whole else "0%"


def build_insights(state: ScoutState) -> list[Insight]:
    a = state["analysis"]
    d, pay, skills = a["demand"], a["pay"], a["skills"]
    n, out = d["postings"], []
    if not n:
        return out

    market = f"; Adzuna lists {d['market_total']:,} matching ads in total" if d["market_total"] else ""
    out.append(Insight(dimension="demand", postings=n, confidence=confidence(n, CONFIDENCE_DEMAND),
                       finding=f"{n} relevant postings from {d['employers']} employers were analysed{market}."))
    out.append(Insight(dimension="demand", postings=n, confidence=confidence(n, CONFIDENCE_DEMAND),
                       finding=f"{d['posted_last_7_days']} of {n} postings ({pct(d['posted_last_7_days'], n)}) "
                               f"were posted in the last 7 days."))
    if d["top_employers"]:
        top = d["top_employers"][0]
        names = ", ".join(f"{e['name']} ({e['postings']})" for e in d["top_employers"][:3])
        out.append(Insight(dimension="demand", postings=n, confidence=confidence(n, CONFIDENCE_DEMAND),
                           finding=f"Top hiring employers: {names}; {top['name']} alone posted "
                                   f"{pct(top['postings'], n)} of the ads."))

    k, cur = pay["disclosed"], pay["currency"]
    if k >= 2:
        out.append(Insight(dimension="pay", postings=k, confidence=confidence(k, CONFIDENCE_PAY),
                           finding=f"Employer-stated pay has a median of {money(pay['median'], cur)} a year, with the "
                                   f"middle 50% between {money(pay['p25'], cur)} and {money(pay['p75'], cur)} "
                                   f"(from {k} postings)."))
    elif k == 1:
        out.append(Insight(dimension="pay", postings=1, confidence="Low",
                           finding=f"Only one posting states pay: {money(pay['median'], cur)} a year."))
    estimates = f"; {pay['predicted_excluded']} more show only Adzuna estimates" if pay["predicted_excluded"] else ""
    out.append(Insight(dimension="pay", postings=n, confidence=confidence(n, CONFIDENCE_DEMAND),
                       finding=f"{k} of {n} postings ({pct(k, n)}) state a salary{estimates}."))

    if skills:
        base = a["skills_extracted"]
        listed = ", ".join(f"{s['name']} ({s['postings']})" for s in skills[:6])
        out.append(Insight(dimension="skills", postings=base, confidence=confidence(skills[0]["postings"], CONFIDENCE_SKILLS),
                           finding=f"Most requested skills, by postings naming them out of {base} that list skills: "
                                   f"{listed}."))
    return out


def recommendations(state: ScoutState, job_title: str) -> Recommendations:
    pay = state["analysis"]["pay"]
    band = None
    if pay["disclosed"] >= MIN_PAY_FOR_BAND:
        band = SalaryBand(currency=pay["currency"], low=pay["p25"], high=pay["p75"], period=pay["period"],
                          postings=pay["disclosed"], confidence=confidence(pay["disclosed"], CONFIDENCE_PAY))
    return Recommendations(job_title=job_title, salary_band=band,
                           top_skills=[s["name"] for s in state["analysis"]["skills"][:5]])


def evidence_text(state: ScoutState, insights: list[Insight]) -> str:
    """Everything the model may cite, as plain lines. The number guard checks its output against this."""
    spec, pay = state["spec"], state["analysis"]["pay"]
    details = ", ".join(f"{k}: {v}" for k, v in spec.model_dump().items() if v and k not in ("role", "location"))
    titles = Counter(p["title"] for p in state["postings"]).most_common(5)
    lines = [f"Role: {spec.role}. Location: {spec.location}." + (f" Details: {details}." if details else "")]
    lines += [f"- [{i.dimension} | {i.confidence} confidence | {i.postings} postings] {i.finding}" for i in insights]
    if titles:
        lines.append("Most common posting titles: " + ", ".join(f"{t} ({c})" for t, c in titles) + ".")
    if pay["disclosed"] >= MIN_PAY_FOR_BAND:
        lines.append(f"Salary band to recommend (middle 50%): {money(pay['p25'], pay['currency'])} to "
                     f"{money(pay['p75'], pay['currency'])} a year.")
    lines += [f"Note: {n}" for n in state["notes"]]
    return "\n".join(lines)


def _numbers(text: str) -> set[float]:
    return {float(m.replace(",", "")) for m in re.findall(r"\d[\d,]*(?:\.\d+)?", text)}


def numbers_ok(text: str, evidence: str) -> bool:
    """True if every number in `text` appears in the evidence. Small counting words like '2-3' are allowed."""
    allowed = _numbers(evidence) | {1.0, 2.0, 3.0}
    return _numbers(text) <= allowed


def search_line(s: SearchLog) -> str:
    a = s["args"]
    where = f"{a.get('title')} in {a.get('where')} ({a.get('country')}, last {a.get('max_days_old', 30)} days"
    where += f", page {a['page']})" if a.get("page", 1) != 1 else ")"
    return f"{where}: failed ({s['error']})" if s["error"] else f"{where}: {s['returned']} returned, {s['added']} kept"


def fallback_draft(state: ScoutState) -> BriefDraft:
    """Code-written brief text, used when the model fails or writes figures we cannot trace."""
    spec, d = state["spec"], state["analysis"]["demand"]
    if not d["postings"]:
        return BriefDraft(
            summary=f"No relevant postings were found for {spec.role} in {spec.location}, so no market figures "
                    "can be given. The run notes say why.",
            job_title=spec.role,
            outlook="Hard to fill",
            outlook_reason="No postings data: the role is rare here or the location is not covered. "
                           "Check both before relying on this rating.",
        )
    return BriefDraft(
        summary=f"{d['postings']} relevant postings for {spec.role} in {spec.location} were analysed. "
                "See the insights below for demand, pay and skills.",
        job_title=spec.role,
        outlook="Competitive",
        outlook_reason="Default rating: the outlook could not be generated from the evidence for this run.",
    )


def assemble(state: ScoutState, insights: list[Insight], draft: BriefDraft, evidence: str,
             extra_notes: list[str]) -> MarketBrief:
    fallback = fallback_draft(state)
    notes = list(extra_notes)
    if not numbers_ok(draft.summary, evidence):
        notes.append("The generated summary cited figures not found in the data, so a plain summary is shown.")
        draft = draft.model_copy(update={"summary": fallback.summary})
    if not numbers_ok(draft.outlook_reason, evidence):
        notes.append("The generated outlook reason cited figures not found in the data, so it was replaced.")
        draft = draft.model_copy(update={"outlook_reason": "Based on the demand and pay evidence above."})

    spec = state["spec"]
    return MarketBrief(
        role=spec.role,
        location=spec.location,
        generated_on=date.today().isoformat(),
        summary=draft.summary,
        insights=insights,
        recommendations=recommendations(state, draft.job_title),
        outlook=HiringOutlook(rating=draft.outlook, reason=draft.outlook_reason),
        run_notes=RunNotes(
            questions=[QA(**c) for c in state["clarifications"]],
            postings_analysed=len(state["postings"]),
            searches=[search_line(s) for s in state["searches"]],
            assumptions=state["assumptions"] + DATA_CAVEATS,
            notes=state["notes"] + notes,
        ),
    )
