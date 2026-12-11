"""Pure functions over postings."""

from scout.analysis import is_relevant, merge_new


def p(id_, title, company="Acme", location="Austin"):
    return {"id": id_, "title": title, "company": company, "location": location}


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
