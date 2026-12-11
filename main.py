"""Command-line runner. Usage: python main.py "Data Analyst, Bangalore" """

import sys
import uuid

from langgraph.types import Command

from scout.graph import build_graph
from scout.state import initial_state


def main() -> None:
    request = " ".join(sys.argv[1:]) or input("Hiring request (role, location): ")
    graph = build_graph()
    config = {"configurable": {"thread_id": str(uuid.uuid4())}}  # one thread per run

    result = graph.invoke(initial_state(request), config)
    while "__interrupt__" in result:  # the graph paused in clarify
        questions = result["__interrupt__"][0].value["questions"]
        print("\nA few questions before I search:")
        answers = [input(f"  {q}\n  > ") for q in questions]
        result = graph.invoke(Command(resume=answers), config)

    print("\nRole spec:", result["spec"].model_dump_json(indent=2))
    print("Search plan:", result["plan"].model_dump_json(indent=2))
    print(f"\nSearches ({result['fetch_rounds']} round(s)):")
    for s in result["searches"]:
        source = "cache" if s["from_cache"] else "LIVE API"
        print(f"  [{source}] {s['args']} -> {s['returned']} returned, {s['added']} new relevant"
              + (f"  ERROR: {s['error']}" if s["error"] else ""))
    live = sum(not s["from_cache"] and not s["error"] for s in result["searches"])
    print(f"Relevant postings: {len(result['postings'])} | live Adzuna calls this run: {live}")
    for label, items in (("Assumptions", result["assumptions"]), ("Notes", result["notes"])):
        if items:
            print(f"{label}:", *items, sep="\n  - ")


if __name__ == "__main__":
    main()
