"""Command-line runner.

Usage: python main.py "Data Analyst, Bangalore" [--out samples/data-analyst-bangalore] [--no-review]
"""

import argparse
import re
import sys
import uuid
from pathlib import Path

from langgraph.types import Command

from scout.graph import build_graph
from scout.memory import Context, open_store
from scout.render import save, to_markdown
from scout.state import initial_state


def run(graph, graph_input, config, context=None) -> dict | None:
    """Run until the graph ends or pauses, printing each finished step. Returns the pause's payload, if any."""
    for update in graph.stream(graph_input, config, stream_mode="updates", context=context):
        for node, value in update.items():
            if node == "__interrupt__":
                return value[0].value
            print(f"  done: {node}", flush=True)
    return None


def ask(pause: dict) -> list[str] | str:
    """Show the pause to the user and return their reply: answers to questions, or a verdict on the plan."""
    if "questions" in pause:
        print("\nA few questions before I search:")
        return [input(f"  {q}\n  > ") for q in pause["questions"]]
    p = pause["plan"]
    print(f"\nSearch plan: {' / '.join(p['titles'])} in {p['where']} ({p['country']}), "
          f"last {p['max_days_old']} days, aiming for {p['target_postings']} relevant postings.")
    return input("  Press Enter to approve, or say what to change\n  > ")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")  # Windows consoles default to a codepage that cannot print the brief
    parser = argparse.ArgumentParser(description="Talent Market Scout: hiring request in, market brief out.")
    parser.add_argument("request", nargs="*", help='e.g. "Data Analyst, Bangalore"')
    parser.add_argument("--out", type=Path, help="output folder (default: runs/<request>)")
    parser.add_argument("--no-review", action="store_true", help="search without asking to approve the plan")
    parser.add_argument("--user", default="default", help="whose saved preferences (currency, work mode) to use")
    args = parser.parse_args()
    request = (" ".join(args.request) or input("Hiring request (role, location): ")).strip()
    if not request:
        parser.error("give a hiring request, e.g. \"Data Analyst, Bangalore\"")

    graph = build_graph(store=open_store())
    config = {"configurable": {"thread_id": str(uuid.uuid4())}}  # one thread per run; memory spans threads
    context = Context(user_id=args.user)

    print("Working (on a free-tier model, rate limits can add pauses of up to a minute)...")
    pause = run(graph, initial_state(request, review_plan=not args.no_review), config, context)
    while pause:  # the graph paused to ask questions or to have the plan approved
        pause = run(graph, Command(resume=ask(pause)), config, context)
    result = graph.get_state(config).values

    live = sum(not s["from_cache"] and not s["error"] for s in result["searches"])
    out = args.out or Path("runs") / re.sub(r"[^a-z0-9]+", "-", request.lower()).strip("-")
    save(result["brief"], result["postings"], out)
    print("\n" + to_markdown(result["brief"]))
    print(f"Saved to {out}/ (brief.json, brief.md, postings.json). Live Adzuna calls this run: {live}")


if __name__ == "__main__":
    main()
