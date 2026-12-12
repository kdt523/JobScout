"""Command-line runner.

Usage: python main.py "Data Analyst, Bangalore" [--out samples/data-analyst-bangalore]
"""

import argparse
import re
import sys
import uuid
from pathlib import Path

from langgraph.types import Command

from scout.graph import build_graph
from scout.render import save, to_markdown
from scout.state import initial_state


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")  # Windows consoles default to a codepage that cannot print the brief
    parser = argparse.ArgumentParser(description="Talent Market Scout: hiring request in, market brief out.")
    parser.add_argument("request", nargs="*", help='e.g. "Data Analyst, Bangalore"')
    parser.add_argument("--out", type=Path, help="output folder (default: runs/<request>)")
    args = parser.parse_args()
    request = " ".join(args.request) or input("Hiring request (role, location): ")

    graph = build_graph()
    config = {"configurable": {"thread_id": str(uuid.uuid4())}}  # one thread per run

    result = graph.invoke(initial_state(request), config)
    while "__interrupt__" in result:  # the graph paused in clarify
        questions = result["__interrupt__"][0].value["questions"]
        print("\nA few questions before I search:")
        answers = [input(f"  {q}\n  > ") for q in questions]
        result = graph.invoke(Command(resume=answers), config)

    live = sum(not s["from_cache"] and not s["error"] for s in result["searches"])
    out = args.out or Path("runs") / re.sub(r"[^a-z0-9]+", "-", request.lower()).strip("-")
    save(result["brief"], result["postings"], out)
    print("\n" + to_markdown(result["brief"]))
    print(f"Saved to {out}/ (brief.json, brief.md, postings.json). Live Adzuna calls this run: {live}")


if __name__ == "__main__":
    main()
