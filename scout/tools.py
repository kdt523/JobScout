"""The jobs API (Adzuna), exposed to the model as a LangChain tool.

Every response is cached on disk by query, so repeating a search costs no API calls.
"""

import hashlib
import json
import time
from pathlib import Path
from typing import TypedDict

import httpx
from langchain_core.tools import tool

from scout.config import RESULTS_PER_PAGE, adzuna_credentials
from scout.schemas import AdzunaCountry

API = "https://api.adzuna.com/v1/api/jobs/{country}/search/{page}"
CACHE_DIR = Path(".cache/adzuna")


class Posting(TypedDict):
    id: str
    title: str
    company: str
    location: str
    created: str               # ISO 8601 date the ad was posted
    salary_min: float | None
    salary_max: float | None
    salary_is_predicted: bool  # True when Adzuna estimated the pay instead of the employer stating it
    contract_time: str | None  # full_time / part_time
    description: str           # Adzuna returns only a snippet, not the full text
    url: str


class SearchResult(TypedDict):
    postings: list[Posting]
    total: int | None   # matches Adzuna reports across all pages
    from_cache: bool


def _get(country: str, page: int, params: dict) -> tuple[dict, bool]:
    """Fetch one results page, from the disk cache when possible. Returns (json, from_cache)."""
    key = hashlib.sha1(json.dumps([country, page, params], sort_keys=True).encode()).hexdigest()
    cached = CACHE_DIR / f"{key}.json"
    if cached.exists():
        return json.loads(cached.read_text(encoding="utf-8")), True

    app_id, app_key = adzuna_credentials()
    query = {**params, "app_id": app_id, "app_key": app_key, "content-type": "application/json"}
    for attempt in range(2):  # one retry only: each attempt may spend scarce quota
        try:
            resp = httpx.get(API.format(country=country, page=page), params=query, timeout=20)
            if resp.status_code == 429 or resp.status_code >= 500:
                raise httpx.HTTPStatusError(f"HTTP {resp.status_code}", request=resp.request, response=resp)
            resp.raise_for_status()
            break
        except (httpx.TimeoutException, httpx.HTTPStatusError, httpx.TransportError):
            if attempt == 1:
                raise
            time.sleep(3)

    data = resp.json()
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cached.write_text(json.dumps(data), encoding="utf-8")
    return data, False


def _posting(r: dict) -> Posting:
    return Posting(
        id=str(r.get("id", "")),
        title=(r.get("title") or "").strip(),
        company=((r.get("company") or {}).get("display_name") or "Unknown").strip(),
        location=((r.get("location") or {}).get("display_name") or "").strip(),
        created=r.get("created") or "",
        salary_min=r.get("salary_min"),
        salary_max=r.get("salary_max"),
        salary_is_predicted=str(r.get("salary_is_predicted", "0")) == "1",
        contract_time=r.get("contract_time"),
        description=(r.get("description") or "").strip(),
        url=r.get("redirect_url") or "",
    )


@tool
def search_jobs(title: str, where: str, country: AdzunaCountry, max_days_old: int = 30, page: int = 1) -> SearchResult:
    """Search live job postings on Adzuna.

    Args:
        title: one job title to search for, e.g. "Data Analyst".
        where: city or region, e.g. "Bangalore" or "Texas".
        country: two-letter Adzuna country code of that location.
        max_days_old: only postings newer than this many days.
        page: results page, starting at 1.
    """
    params = {"what": title, "where": where, "max_days_old": max_days_old, "results_per_page": RESULTS_PER_PAGE}
    data, from_cache = _get(country, page, params)
    return SearchResult(
        postings=[_posting(r) for r in data.get("results", [])],
        total=data.get("count"),
        from_cache=from_cache,
    )
