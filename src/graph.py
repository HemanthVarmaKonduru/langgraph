"""Research Assistant Agent built with LangGraph.

Implements a stateful, multi-step research workflow:
1. Plan research approach
2. Search the web for information
3. Analyze and synthesize findings
4. Generate a comprehensive report

Uses conditional edges to loop between search and analysis
until sufficient information is gathered.
"""

import operator
from typing import Annotated, TypedDict

from dotenv import load_dotenv
from langchain_community.tools.tavily_search import TavilySearchResults
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_openai import ChatOpenAI
from langgraph.graph import END, StateGraph

load_dotenv()


# ---------------------------------------------------------------------------
# State
# ---------------------------------------------------------------------------

class ResearchState(TypedDict):
    """State maintained across the research workflow."""
    query: str
    plan: str
    search_queries: list[str]
    search_results: Annotated[list[str], operator.add]
    analysis: str
    report: str
    iteration: int
    max_iterations: int


# ---------------------------------------------------------------------------
# Tools
# ---------------------------------------------------------------------------

search_tool = TavilySearchResults(max_results=5)
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)


# ---------------------------------------------------------------------------
# Nodes
# ---------------------------------------------------------------------------

def plan_research(state: ResearchState) -> dict:
    """Create a research plan with targeted search queries."""
    prompt = f"""You are a research planning expert. Given the topic below,
create a research plan with 3 specific search queries that will gather
comprehensive information.

Topic: {state['query']}

Respond with exactly 3 search queries, one per line. No numbering or bullets."""

    response = llm.invoke([HumanMessage(content=prompt)])
    queries = [q.strip() for q in response.content.strip().split("\n") if q.strip()][:3]

    return {
        "plan": response.content,
        "search_queries": queries,
        "iteration": 0,
        "max_iterations": state.get("max_iterations", 2),
    }


def search_web(state: ResearchState) -> dict:
    """Execute web searches for current iteration queries."""
    iteration = state["iteration"]
    queries = state["search_queries"]

    if iteration >= len(queries):
        return {"search_results": []}

    query = queries[iteration]
    try:
        results = search_tool.invoke(query)
        formatted = []
        for r in results:
            formatted.append(f"Source: {r.get('url', 'N/A')}\n{r.get('content', '')}\n")
        return {"search_results": [f"--- Search: {query} ---\n" + "\n".join(formatted)]}
    except Exception as e:
        return {"search_results": [f"Search failed for '{query}': {str(e)}"]}


def analyze_results(state: ResearchState) -> dict:
    """Analyze search results and determine if more research is needed."""
    all_results = "\n\n".join(state["search_results"])

    prompt = f"""Analyze the following research results for the topic: {state['query']}

Results so far:
{all_results}

Provide a brief analysis of what we've learned and what gaps remain.
Be concise (3-5 sentences)."""

    response = llm.invoke([HumanMessage(content=prompt)])
    return {
        "analysis": response.content,
        "iteration": state["iteration"] + 1,
    }


def generate_report(state: ResearchState) -> dict:
    """Generate a comprehensive research report from all gathered data."""
    all_results = "\n\n".join(state["search_results"])

    prompt = f"""You are a research report writer. Create a comprehensive,
well-structured report based on the research below.

Topic: {state['query']}

Research Analysis: {state['analysis']}

Source Data:
{all_results}

Write a clear, informative report in Markdown format with:
- Executive Summary
- Key Findings (3-5 bullet points)
- Detailed Analysis
- Sources

Be factual and cite sources where possible."""

    response = llm.invoke([HumanMessage(content=prompt)])
    return {"report": response.content}


# ---------------------------------------------------------------------------
# Conditional Edge
# ---------------------------------------------------------------------------

def should_continue_research(state: ResearchState) -> str:
    """Decide whether to continue searching or generate the report."""
    if state["iteration"] < min(len(state["search_queries"]), state["max_iterations"]):
        return "search"
    return "report"


# ---------------------------------------------------------------------------
# Graph
# ---------------------------------------------------------------------------

def build_research_graph() -> StateGraph:
    """Build and compile the research assistant graph."""
    graph = StateGraph(ResearchState)

    # Add nodes
    graph.add_node("plan", plan_research)
    graph.add_node("search", search_web)
    graph.add_node("analyze", analyze_results)
    graph.add_node("report", generate_report)

    # Define edges
    graph.set_entry_point("plan")
    graph.add_edge("plan", "search")
    graph.add_edge("search", "analyze")
    graph.add_conditional_edges(
        "analyze",
        should_continue_research,
        {"search": "search", "report": "report"},
    )
    graph.add_edge("report", END)

    return graph.compile()


# Compiled graph instance
research_agent = build_research_graph()
