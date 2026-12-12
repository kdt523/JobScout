"""Confidence rules, the number guard and the Markdown output."""

from scout.brief import confidence, numbers_ok
from scout.render import to_markdown
from scout.schemas import (QA, HiringOutlook, Insight, MarketBrief, Recommendations, RunNotes, SalaryBand)


def test_confidence_thresholds():
    assert [confidence(n, (30, 10)) for n in (30, 29, 10, 9, 0)] == ["High", "Medium", "Medium", "Low", "Low"]


def test_number_guard_accepts_evidence_figures_only():
    evidence = "Median INR 1,275,000 from 6 postings; 15 of 50 (30%) posted in the last 7 days."
    assert numbers_ok("A median of INR 1,275,000, based on 6 postings.", evidence)
    assert numbers_ok("30% of ads are under a week old; 2-3 strong employers lead.", evidence)
    assert not numbers_ok("Pay averages INR 1,300,000.", evidence)
    assert not numbers_ok("About 1.3 million rupees.", evidence)


def test_markdown_has_every_required_section():
    b = MarketBrief(
        role="Data Analyst", location="Bangalore", generated_on="2026-12-12", summary="A busy market.",
        insights=[Insight(dimension="pay", finding="Median INR 1,275,000.", confidence="Low", postings=6)],
        recommendations=Recommendations(job_title="Data Analyst", top_skills=["SQL", "Power BI"],
                                        salary_band=SalaryBand(currency="INR", low=1_100_000, high=1_562_500,
                                                               period="annual", postings=6, confidence="Low")),
        outlook=HiringOutlook(rating="Competitive", reason="Many employers."),
        run_notes=RunNotes(questions=[QA(question="Which city?", answer="Bangalore")], postings_analysed=50,
                           searches=["Analyst in Pune (in, last 30 days): 50 returned, 40 kept"],
                           assumptions=["Pay is employer-stated only."], notes=[]),
    )
    md = to_markdown(b)
    for part in ("## Summary", "## Hiring outlook: 🟡 Competitive", "## Insights", "| Pay | Median INR 1,275,000. | Low | 6 |",
                 "## Recommendations", "INR 1,100,000 – 1,562,500 a year (middle 50% of 6 employer-stated salaries; Low confidence)", "SQL, Power BI", "## Run notes",
                 "Which city? → *Bangalore*", "The Adzuna API",
                 "  - Analyst in Pune (in, last 30 days): 50 returned, 40 kept"):
        assert part in md, part
