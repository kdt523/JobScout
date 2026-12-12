"""Pure functions over postings."""

from datetime import date

from scout.analysis import annual_pay, compensation, count_skills, demand, is_relevant, merge_new


def p(id_, title, company="Acme", location="Austin"):
    return {"id": id_, "title": title, "company": company, "location": location}


def test_bad_dates_are_skipped_not_fatal():
    posts = [{"company": "A", "created": "2026-12-10T00:00:00Z"}, {"company": "B", "created": "not a date"},
             {"company": "C", "created": ""}]
    d = demand(posts, date(2026, 12, 12), None)
    assert d["postings"] == 3 and d["posted_last_7_days"] == 1 and d["newest"] == d["oldest"] == "2026-12-10"


def test_relevance_needs_every_word_of_one_variant():
    variants = ["Software Engineer", "Software Developer"]
    assert is_relevant("Senior Software Engineer, Payments", variants)
    assert is_relevant("Java Software Developer", variants)
    assert not is_relevant("Civil Engineer", variants)
    assert not is_relevant("Software Sales Manager", variants)


def test_merge_drops_duplicates_by_id_and_by_repost():
    existing = [p("1", "Software Engineer")]
    incoming = [
        p("1", "Software Engineer"),                 # same id
        p("2", "software engineer"),                 # repost: same title, company, place
        p("3", "Software Engineer", company="Beta"),  # different company: keep
        p("3", "Software Engineer", company="Beta"),  # duplicate within the batch
    ]
    assert [x["id"] for x in merge_new(existing, incoming, ["Software Engineer"])] == ["3"]


# --- Demand, pay and skills ---


def job(created="2026-12-01", company="Acme", lo=None, hi=None, predicted=False):
    return {"id": "x", "title": "Data Analyst", "company": company, "location": "", "created": created,
            "salary_min": lo, "salary_max": hi, "salary_is_predicted": predicted, "contract_time": None,
            "description": "", "url": ""}


def test_demand_counts_recency_and_top_employers():
    jobs = [job("2026-12-10", "A"), job("2026-12-09", "A"), job("2026-11-20", "B"), job("2026-10-01", "Unknown")]
    d = demand(jobs, date(2026, 12, 12), market_total=212)
    assert (d["postings"], d["employers"], d["posted_last_7_days"], d["posted_last_30_days"]) == (4, 2, 2, 3)
    assert d["top_employers"][0] == {"name": "A", "postings": 2}
    assert (d["newest"], d["oldest"], d["market_total"]) == ("2026-12-10", "2026-10-01", 212)


def test_pay_uses_only_employer_stated_salaries():
    jobs = [job(lo=100_000, hi=140_000),   # midpoint 120k
            job(lo=90_000),                # only a minimum: 90k
            job(lo=50, hi=50),             # hourly: 50 x 2080 = 104k
            job(lo=500_000, predicted=True),  # Adzuna estimate: excluded
            job()]                          # no salary
    pay = compensation(jobs, "us")
    assert pay["currency"] == "USD" and pay["period"] == "annual"
    assert (pay["disclosed"], pay["disclosed_share"], pay["predicted_excluded"], pay["hourly_converted"]) == (3, 0.6, 1, 1)
    assert (pay["p25"], pay["median"], pay["p75"]) == (97_000, 104_000, 112_000)


def test_pay_with_one_or_no_salaries_does_not_crash():
    assert compensation([job(lo=60_000)], "gb")["median"] == 60_000
    empty = compensation([], "in")
    assert empty["median"] is None and empty["disclosed_share"] == 0.0 and empty["currency"] == "INR"
    assert annual_pay(job(lo=0, hi=None)) is None


def test_skills_merge_variants_and_count_once_per_posting():
    per_posting = [["Postgres", "PostgreSQL", "Python"], ["postgresql", "Power BI"], ["PowerBI", "python"], []]
    skills = [(s["name"], s["postings"], s["share"]) for s in count_skills(per_posting)]
    assert sorted(skills) == [("PostgreSQL", 2, 0.667), ("Power BI", 2, 0.667), ("Python", 2, 0.667)]
