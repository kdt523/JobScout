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


def run(graph, graph_input, config) -> list[str] | None:
    """Run until the graph ends or pauses, printing each finished step. Returns the questions if it paused."""
    for update in graph.stream(graph_input, config, stream_mode="updates"):
        for node, value in update.items():
            if node == "__interrupt__":
                return value[0].value["questions"]
            print(f"  done: {node}", flush=True)
    return None


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")  # Windows consoles default to a codepage that cannot print the brief
    parser = argparse.ArgumentParser(description="Talent Market Scout: hiring request in, market brief out.")
    parser.add_argument("request", nargs="*", help='e.g. "Data Analyst, Bangalore"')
    parser.add_argument("--out", type=Path, help="output folder (default: runs/<request>)")
    args = parser.parse_args()
    request = (" ".join(args.request) or input("Hiring request (role, location): ")).strip()
    if not request:
        parser.error("give a hiring request, e.g. \"Data Analyst, Bangalore\"")

    graph = build_graph()
    config = {"configurable": {"thread_id": str(uuid.uuid4())}}  # one thread per run

    print("Working (on a free-tier model, rate limits can add pauses of up to a minute)...")
    questions = run(graph, initial_state(request), config)
    while questions:  # the graph paused in clarify
        print("\nA few questions before I search:")
        answers = [input(f"  {q}\n  > ") for q in questions]
        questions = run(graph, Command(resume=answers), config)
    result = graph.get_state(config).values

    live = sum(not s["from_cache"] and not s["error"] for s in result["searches"])
    out = args.out or Path("runs") / re.sub(r"[^a-z0-9]+", "-", request.lower()).strip("-")
    save(result["brief"], result["postings"], out)
    print("\n" + to_markdown(result["brief"]))
    print(f"Saved to {out}/ (brief.json, brief.md, postings.json). Live Adzuna calls this run: {live}")


if __name__ == "__main__":
    main()
