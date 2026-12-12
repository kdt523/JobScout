"""Long-term memory: a user's stated preferences, kept in a LangGraph Store across runs.

Only what the user said themselves is saved, never a guess; a saved value fills a gap in a later request
and is listed in the brief's assumptions, so the user can see where it came from.
"""

import sqlite3
from dataclasses import dataclass
from pathlib import Path

from langgraph.store.base import BaseStore
from langgraph.store.sqlite import SqliteStore

from scout.schemas import RoleSpec

REMEMBERED = ("currency", "work_mode")  # client-level habits; seniority belongs to one role
STORE_PATH = Path(".cache/preferences.db")


@dataclass
class Context:
    """Per-run context, passed to the graph alongside the state."""

    user_id: str = "default"


def _namespace(user_id: str) -> tuple[str, str]:
    return "preferences", user_id


def recall(store: BaseStore | None, user_id: str) -> dict:
    item = store.get(_namespace(user_id), "defaults") if store else None
    return item.value if item else {}


def remember(store: BaseStore | None, user_id: str, stated: RoleSpec) -> None:
    """Save the preferences the user stated in this request, keeping earlier ones they did not restate."""
    new = {k: getattr(stated, k) for k in REMEMBERED if getattr(stated, k)}
    if store and new:
        store.put(_namespace(user_id), "defaults", recall(store, user_id) | new)


def apply_saved(spec: RoleSpec, saved: dict) -> tuple[RoleSpec, list[str]]:
    """Fill fields the request left empty from saved preferences. Returns the spec and a note per field used."""
    filled = {k: v for k, v in saved.items() if k in REMEMBERED and getattr(spec, k) is None}
    notes = [f"Used your saved preference from an earlier run: {k.replace('_', ' ')} = {v}." for k, v in filled.items()]
    return spec.model_copy(update=filled), notes


def open_store(path: Path | None = None) -> SqliteStore:
    """A Store on disk, so preferences survive between runs of the CLI."""
    path = path or STORE_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path, check_same_thread=False, isolation_level=None)  # autocommit, as the store expects
    store = SqliteStore(conn)
    store.setup()
    return store
