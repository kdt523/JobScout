"""Pure Python over postings: no LLM, no I/O. Every number in the brief comes from here."""

import re
import statistics
from collections import Counter
from datetime import date
from typing import TypedDict

from scout.tools import Posting

# Adzuna reports pay in the country's own currency.
CURRENCY = {
    "gb": "GBP", "us": "USD", "ca": "CAD", "au": "AUD", "nz": "NZD", "in": "INR", "sg": "SGD", "za": "ZAR",
    "br": "BRL", "mx": "MXN", "pl": "PLN", "ch": "CHF",
    "at": "EUR", "be": "EUR", "de": "EUR", "es": "EUR", "fr": "EUR", "it": "EUR", "nl": "EUR",
}
HOURLY_BELOW = 300      # a stated pay figure below this is read as hourly, not annual
HOURS_PER_YEAR = 2080   # 40 hours x 52 weeks

# Spellings that normalise to different keys but mean the same skill.
SKILL_ALIASES = {
    "postgres": "postgresql", "js": "javascript", "ts": "typescript", "golang": "go", "k8s": "kubernetes",
    "react": "reactjs", "node": "nodejs", "msexcel": "excel", "microsoftexcel": "excel", "amazonwebservices": "aws",
    "gcp": "googlecloud", "googlecloudplatform": "googlecloud", "ml": "machinelearning", "msazure": "azure",
    "microsoftazure": "azure", "microsoftpowerbi": "powerbi", "sklearn": "scikitlearn", "nlp": "naturallanguageprocessing",
    "ai": "artificialintelligence", "gcpbigquery": "bigquery", "googlebigquery": "bigquery",
}

_STOPWORDS = {"and", "of", "the", "for", "a", "an", "in", "to", "with"}


def _tokens(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9+#.]+", text.lower())) - _STOPWORDS


def is_relevant(title: str, variants: list[str]) -> bool:
    """A posting is relevant if its title contains every word of at least one planned title variant.

    "Senior Data Analyst - Python" matches "Data Analyst"; "Data Engineer" does not.
    """
    words = _tokens(title)
    return any(_tokens(v) <= words for v in variants if _tokens(v))


def _key(p: Posting) -> tuple[str, str, str]:
    """Same title at the same company in the same place counts as one job, even if reposted."""
    return p["title"].lower(), p["company"].lower(), p["location"].lower()


def merge_new(existing: list[Posting], incoming: list[Posting], variants: list[str]) -> list[Posting]:
    """Return the incoming postings that are relevant and not duplicates of each other or of existing ones."""
    seen_ids = {p["id"] for p in existing}
    seen_keys = {_key(p) for p in existing}
    new = []
    for p in incoming:
        if p["id"] in seen_ids or _key(p) in seen_keys or not is_relevant(p["title"], variants):
            continue
        seen_ids.add(p["id"])
        seen_keys.add(_key(p))
        new.append(p)
    return new


# --- Demand ---

class Employer(TypedDict):
    name: str
    postings: int


class Demand(TypedDict):
    postings: int                   # relevant postings analysed
    employers: int                  # distinct companies among them
    top_employers: list[Employer]
    posted_last_7_days: int
    posted_last_30_days: int
    newest: str | None              # ISO date of the newest posting
    oldest: str | None
    market_total: int | None        # matching ads the jobs API reports in total, beyond those fetched


def _posted(p: Posting) -> date | None:
    try:
        return date.fromisoformat(p["created"][:10])
    except ValueError:
        return None


def demand(postings: list[Posting], today: date, market_total: int | None) -> Demand:
    dates = sorted(d for d in map(_posted, postings) if d)
    ages = [(today - d).days for d in dates]
    employers = Counter(p["company"] for p in postings if p["company"] != "Unknown")
    return Demand(
        postings=len(postings),
        employers=len(employers),
        top_employers=[Employer(name=n, postings=c) for n, c in employers.most_common(5)],
        posted_last_7_days=sum(a <= 7 for a in ages),
        posted_last_30_days=sum(a <= 30 for a in ages),
        newest=dates[-1].isoformat() if dates else None,
        oldest=dates[0].isoformat() if dates else None,
        market_total=market_total,
    )


# --- Compensation ---

class Pay(TypedDict):
    currency: str
    period: str                     # always "annual": hourly figures are converted
    disclosed: int                  # postings with an employer-stated salary
    disclosed_share: float          # disclosed / all postings, 0-1
    predicted_excluded: int         # postings whose only salary was an Adzuna estimate, left out
    hourly_converted: int           # disclosed figures read as hourly and annualised
    median: float | None
    p25: float | None               # middle 50% runs from p25 to p75
    p75: float | None


def annual_pay(p: Posting) -> tuple[float, bool] | None:
    """Midpoint of the employer-stated range, annualised. Returns (pay, was_hourly), or None if not stated."""
    if p["salary_is_predicted"]:
        return None
    bounds = [b for b in (p["salary_min"], p["salary_max"]) if b]
    if not bounds:
        return None
    mid = sum(bounds) / len(bounds)
    return (mid * HOURS_PER_YEAR, True) if mid < HOURLY_BELOW else (mid, False)


def compensation(postings: list[Posting], country: str) -> Pay:
    stated = [r for r in map(annual_pay, postings) if r]
    values = sorted(v for v, _ in stated)
    if len(values) >= 2:
        p25, median, p75 = statistics.quantiles(values, n=4, method="inclusive")
    else:
        p25 = median = p75 = values[0] if values else None
    return Pay(
        currency=CURRENCY.get(country, "local currency"),
        period="annual",
        disclosed=len(values),
        disclosed_share=round(len(values) / len(postings), 3) if postings else 0.0,
        predicted_excluded=sum(1 for p in postings if p["salary_is_predicted"] and (p["salary_min"] or p["salary_max"])),
        hourly_converted=sum(hourly for _, hourly in stated),
        median=_round(median), p25=_round(p25), p75=_round(p75),
    )


def _round(x: float | None) -> float | None:
    return None if x is None else round(x, -2)  # to the nearest 100: more precision would be false


# --- Skills ---

class Skill(TypedDict):
    name: str
    postings: int       # postings asking for it, each counted once
    share: float        # postings / postings with skills extracted, 0-1


def skill_key(name: str) -> str:
    """'Power BI', 'power-bi' and 'PowerBI' all become 'powerbi'; known aliases map to one key."""
    key = re.sub(r"[^a-z0-9+#]", "", name.lower())
    return SKILL_ALIASES.get(key, key)


def count_skills(per_posting: list[list[str]], top: int = 15) -> list[Skill]:
    """Count each skill once per posting, merging spelling variants."""
    counts: Counter[str] = Counter()
    spellings: dict[str, Counter[str]] = {}
    for skills in per_posting:
        for key in {skill_key(s) for s in skills if skill_key(s)}:
            counts[key] += 1
        for s in skills:
            spellings.setdefault(skill_key(s), Counter())[s.strip()] += 1
    base = sum(1 for skills in per_posting if skills)

    def display(key: str) -> str:  # most used spelling; on a tie the fuller, capitalised one ("PostgreSQL")
        return max(spellings[key], key=lambda s: (spellings[key][s], len(s), s != s.lower()))

    return [Skill(name=display(k), postings=n, share=round(n / base, 3)) for k, n in counts.most_common(top)]
