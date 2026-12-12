"""The Adzuna client: caching and which failures it retries. No real network calls."""

import httpx
import pytest

from scout import tools


class FakeGet:
    """Stands in for httpx.get, answering with the scripted status codes in order."""

    def __init__(self, *statuses):
        self.statuses, self.calls = list(statuses), 0

    def __call__(self, url, params, timeout):
        self.calls += 1
        return httpx.Response(self.statuses.pop(0), json={"count": 1, "results": [{"id": 7, "title": "Analyst"}]},
                              request=httpx.Request("GET", url))


@pytest.fixture
def api(monkeypatch, tmp_path):
    monkeypatch.setattr(tools, "CACHE_DIR", tmp_path)
    monkeypatch.setattr(tools, "adzuna_credentials", lambda: ("id", "key"))
    monkeypatch.setattr(tools.time, "sleep", lambda s: None)

    def install(*statuses):
        fake = FakeGet(*statuses)
        monkeypatch.setattr(tools.httpx, "get", fake)
        return fake
    return install


ARGS = {"title": "Analyst", "where": "Pune", "country": "in"}


def test_second_identical_search_comes_from_cache(api):
    fake = api(200)
    first, second = tools.search_jobs.invoke(ARGS), tools.search_jobs.invoke(ARGS)
    assert fake.calls == 1 and not first["from_cache"] and second["from_cache"]
    assert second["postings"][0]["id"] == "7" and second["total"] == 1


def test_transient_error_is_retried_once(api):
    fake = api(503, 200)
    assert tools.search_jobs.invoke(ARGS)["postings"] and fake.calls == 2


@pytest.mark.parametrize("statuses", [(401,), (429, 429)])
def test_client_errors_are_not_retried_and_not_cached(api, tmp_path, statuses):
    fake = api(*statuses)
    with pytest.raises(httpx.HTTPStatusError):
        tools.search_jobs.invoke(ARGS)
    assert fake.calls == len(statuses) and not list(tmp_path.iterdir())
