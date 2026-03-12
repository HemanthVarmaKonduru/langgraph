# LangGraph Research Assistant

An AI-powered research agent built with [LangGraph](https://langchain-ai.github.io/langgraph/) that performs iterative web research — planning search queries, searching the web, analyzing results, and generating comprehensive research reports.

## How It Works

```
┌────────┐     ┌────────┐     ┌─────────┐     ┌────────┐
│  PLAN  │────>│ SEARCH │────>│ ANALYZE │──┬──>│ REPORT │
│        │     │  (web) │     │         │  │   │        │
└────────┘     └────────┘     └─────────┘  │   └────────┘
                   ^                       │
                   │     need more data?   │
                   └───────────────────────┘
```

The agent uses a **stateful graph** with conditional edges:

1. **Plan** — LLM generates 3 targeted search queries for the topic
2. **Search** — Tavily API searches the web for each query
3. **Analyze** — LLM analyzes findings and identifies knowledge gaps
4. **Loop or Report** — If more data is needed, loops back to search; otherwise generates a Markdown report

## Quick Start

### Prerequisites
- Python 3.10+
- [OpenAI API key](https://platform.openai.com/api-keys)
- [Tavily API key](https://tavily.com/) (free tier: 1000 searches/month)

### Setup

```bash
git clone https://github.com/HemanthVarmaKonduru/langgraph.git
cd langgraph

python -m venv .venv
source .venv/bin/activate

pip install -r requirements.txt

cp .env.example .env
# Add your API keys to .env
```

### CLI

```bash
# Interactive mode
python main.py

# Direct query
python main.py "Latest advances in quantum computing 2025"
```

### Streamlit Web UI

```bash
streamlit run streamlit_app.py
```

## Project Structure

```
langgraph/
├── src/
│   └── graph.py           # LangGraph state machine (nodes, edges, state)
├── tests/
│   └── test_graph.py      # Graph structure tests
├── main.py                # CLI entry point
├── streamlit_app.py       # Web interface
├── requirements.txt
├── .env.example
└── LICENSE
```

## Key Concepts Demonstrated

- **StateGraph** — Typed state management across nodes
- **Conditional Edges** — Dynamic routing based on research progress
- **Tool Integration** — Tavily web search as a LangChain tool
- **Iterative Workflow** — Loop between search and analysis until satisfied

## Tech Stack

| Component | Technology |
|-----------|-----------|
| Graph Framework | LangGraph |
| LLM | OpenAI GPT-4o-mini |
| Web Search | Tavily API |
| Web UI | Streamlit |
| Orchestration | LangChain |

## License

MIT License — see [LICENSE](LICENSE) for details.
