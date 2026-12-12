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
    country: AdzunaCountry = Field(description="Two-letter Adzuna country code for the location.")
    max_days_old: int = Field(description="Only postings newer than this many days (7-60).")
