"""Turns a MarketBrief into Markdown and writes the run's output files."""

import json
from pathlib import Path

from scout.schemas import MarketBrief
from scout.tools import Posting

OUTLOOK_ICON = {"Favourable": "🟢", "Competitive": "🟡", "Hard to fill": "🔴"}


def to_markdown(b: MarketBrief) -> str:
    rec, band = b.recommendations, b.recommendations.salary_band
    notes = b.run_notes
    lines = [
        f"# Talent market brief: {b.role}, {b.location}",
        f"*Generated {b.generated_on} from {notes.postings_analysed} job postings. Source: [The Adzuna API](https://www.adzuna.co.uk).*",
        "",
        "## Summary",
        b.summary,
        "",
        f"## Hiring outlook: {OUTLOOK_ICON[b.outlook.rating]} {b.outlook.rating}",
        b.outlook.reason,
        "",
        "## Insights",
        "| Area | Finding | Confidence | Postings |",
        "|---|---|---|---|",
        *[f"| {i.dimension.title()} | {i.finding} | {i.confidence} | {i.postings} |" for i in b.insights],
        "",
        "*Confidence: High = strong, consistent evidence, safe to share; Medium = share with a caveat; "
        "Low = thin evidence, directional only.*",
        "",
        "## Recommendations",
        f"- **Job title:** {rec.job_title}",
        f"- **Salary band:** {band.currency} {band.low:,.0f} – {band.high:,.0f} a year "
        f"(middle 50% of {band.postings} employer-stated salaries; {band.confidence} confidence)" if band else
        "- **Salary band:** not recommended: too few postings state pay",
        f"- **Lead the job description with:** {', '.join(rec.top_skills)}" if rec.top_skills else
        "- **Lead the job description with:** no skills could be extracted",
        "",
        "## Run notes",
        f"- **Postings analysed:** {notes.postings_analysed}",
        "- **Searches:**" if notes.searches else "- **Searches:** none",
        *[f"  - {s}" for s in notes.searches],
    ]
    if notes.questions:
        lines.append("- **Questions asked:**")
        lines += [f"  - {q.question} → *{q.answer}*" for q in notes.questions]
    else:
        lines.append("- **Questions asked:** none, the request was clear")
    for title, items in (("Assumptions", notes.assumptions), ("Notes", notes.notes)):
        if items:
            lines.append(f"- **{title}:**")
            lines += [f"  - {x}" for x in items]
    return "\n".join(lines) + "\n"


def save(b: MarketBrief, postings: list[Posting], out_dir: Path) -> Path:
    """Write brief.json, brief.md and postings.json (the evidence every number traces back to)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "brief.json").write_text(b.model_dump_json(indent=2), encoding="utf-8")
    (out_dir / "brief.md").write_text(to_markdown(b), encoding="utf-8")
    (out_dir / "postings.json").write_text(json.dumps(postings, indent=2, ensure_ascii=False), encoding="utf-8")
    return out_dir
