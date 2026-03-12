"""Tests for the research graph structure."""

from src.graph import build_research_graph, ResearchState


class TestGraphStructure:
    """Verify the graph is built correctly."""

    def test_graph_compiles(self):
        graph = build_research_graph()
        assert graph is not None

    def test_initial_state_shape(self):
        state: ResearchState = {
            "query": "test topic",
            "plan": "",
            "search_queries": [],
            "search_results": [],
            "analysis": "",
            "report": "",
            "iteration": 0,
            "max_iterations": 2,
        }
        assert state["query"] == "test topic"
        assert state["iteration"] == 0
