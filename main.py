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
    if result["assumptions"]:
        print("Assumptions:", *result["assumptions"], sep="\n  - ")


if __name__ == "__main__":
    main()
