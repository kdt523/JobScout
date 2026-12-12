"""Pydantic models for everything the LLM returns. Each one is filled via structured output, never parsed from free text."""

from typing import Literal

from pydantic import BaseModel, Field

# Countries the Adzuna API covers; the plan must pick one of these.
AdzunaCountry = Literal[
    "at", "au", "be", "br", "ca", "ch", "de", "es", "fr", "gb",
    "in", "it", "mx", "nl", "nz", "pl", "sg", "us", "za",
]


class RoleSpec(BaseModel):
    """The hiring request, normalised."""

    role: str = Field(description="Specific job title, e.g. 'Software Engineer', not 'Engineer'.")
    location: str = Field(description="City, region or country as the user means it.")
    seniority: str | None = Field(None, description="e.g. junior, mid, senior; null if not given.")
    work_mode: Literal["remote", "onsite", "hybrid"] | None = Field(None, description="Null if not given.")
    currency: str | None = Field(None, description="ISO code such as INR or USD; null if not given.")


class Assessment(BaseModel):
    """Is the request specific enough to search for? If not, what should we ask?"""

    spec: RoleSpec = Field(description="Best current reading of the request, including clarification answers.")
    is_clear: bool = Field(description="True if the role and location are specific enough to search.")
    questions: list[str] = Field(description="1-3 short targeted questions if not clear, else empty.")
    assumptions: list[str] = Field(description="Every guess made to fill gaps, in plain words. Empty if none.")


class PostingSkills(BaseModel):
    i: int = Field(description="The posting's number as given in the input.")
    skills: list[str] = Field(description="Skills this posting asks for; empty if none are stated.")


class SkillExtraction(BaseModel):
    """Skills per posting. Counting and merging happen in Python, not here."""

    postings: list[PostingSkills] = Field(description="One entry per input posting, in input order.")


class SearchPlan(BaseModel):
    """How to query the jobs API."""

    titles: list[str] = Field(description="2-4 job title variants, most specific first.")
    where: str = Field(description="Location string for the jobs API, e.g. 'Bangalore' or 'Austin, Texas'.")
    country: AdzunaCountry | None = Field(
        description="Two-letter Adzuna country code for the location; null if its country is not in the list.")
    max_days_old: int = Field(description="Only postings newer than this many days (7-60).")
    target_postings: int = Field(description="Relevant postings to collect for a solid sample (20-50).")


# --- The market brief ---

Confidence = Literal["High", "Medium", "Low"]
OutlookRating = Literal["Favourable", "Competitive", "Hard to fill"]


class BriefDraft(BaseModel):
    """The judgment parts of the brief, written by the model from the evidence."""

    summary: str = Field(description="2-3 sentences on the market for this role and location.")
    job_title: str = Field(description="The job title to advertise under.")
    outlook: OutlookRating
    outlook_reason: str = Field(description="One line citing the evidence behind the outlook.")


class Insight(BaseModel):
    dimension: Literal["demand", "pay", "skills"]
    finding: str
    confidence: Confidence
    postings: int = Field(description="Number of postings behind this finding.")


class SalaryBand(BaseModel):
    currency: str
    low: float          # 25th percentile of employer-stated pay
    high: float         # 75th percentile
    period: str
    postings: int       # postings the band is based on
    confidence: Confidence


class Recommendations(BaseModel):
    job_title: str
    salary_band: SalaryBand | None   # None when too few postings state pay
    top_skills: list[str]


class HiringOutlook(BaseModel):
    rating: OutlookRating
    reason: str


class QA(BaseModel):
    question: str
    answer: str


class RunNotes(BaseModel):
    questions: list[QA]
    postings_analysed: int
    searches: list[str]         # each search made and what it found
    assumptions: list[str]
    notes: list[str]


class MarketBrief(BaseModel):
    role: str
    location: str
    generated_on: str           # ISO date
    summary: str
    insights: list[Insight]
    recommendations: Recommendations
    outlook: HiringOutlook
    run_notes: RunNotes
