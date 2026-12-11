"""Pure Python over postings: no LLM, no I/O. Every number in the brief comes from here."""

import re

from scout.tools import Posting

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
