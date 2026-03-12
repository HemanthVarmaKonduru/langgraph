"""CLI entry point for the LangGraph Research Assistant."""

import sys

from dotenv import load_dotenv

load_dotenv()

from src.graph import research_agent


def main() -> None:
    query = " ".join(sys.argv[1:]) if len(sys.argv) > 1 else None

    if not query:
        print("\n" + "=" * 50)
        print("  LangGraph Research Assistant")
        print("=" * 50 + "\n")
        query = input("Research topic: ").strip()
        if not query:
            print("No topic provided. Exiting.")
            sys.exit(1)

    print(f"\nResearching: {query}\n")

    initial_state = {
        "query": query,
        "plan": "",
        "search_queries": [],
        "search_results": [],
        "analysis": "",
        "report": "",
        "iteration": 0,
        "max_iterations": 3,
    }

    try:
        result = research_agent.invoke(initial_state)
        print("\n" + "=" * 50)
        print("  RESEARCH REPORT")
        print("=" * 50 + "\n")
        print(result["report"])
    except Exception as e:
        print(f"\nError: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
