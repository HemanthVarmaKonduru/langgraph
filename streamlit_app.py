"""Streamlit web interface for the LangGraph Research Assistant."""

import streamlit as st
from dotenv import load_dotenv

load_dotenv()

st.set_page_config(page_title="Research Assistant", page_icon="🔍", layout="wide")

st.title("🔍 LangGraph Research Assistant")
st.markdown("*AI-powered research agent with iterative web search and analysis*")
st.divider()

query = st.text_input(
    "Research Topic",
    placeholder="e.g., Latest advances in quantum computing 2025",
)

max_iterations = st.slider("Search Depth", min_value=1, max_value=5, value=3)

if st.button("🚀 Start Research", type="primary", use_container_width=True):
    if not query:
        st.error("Please enter a research topic.")
    else:
        from src.graph import research_agent

        initial_state = {
            "query": query,
            "plan": "",
            "search_queries": [],
            "search_results": [],
            "analysis": "",
            "report": "",
            "iteration": 0,
            "max_iterations": max_iterations,
        }

        with st.status("🤖 Researching...", expanded=True) as status:
            st.write("📋 Planning research approach...")

            try:
                result = research_agent.invoke(initial_state)

                status.update(label="✅ Research complete!", state="complete")

                # Show plan
                with st.expander("📋 Research Plan", expanded=False):
                    st.write(result.get("plan", ""))

                # Show analysis
                with st.expander("🔬 Analysis Notes", expanded=False):
                    st.write(result.get("analysis", ""))

                # Show report
                st.markdown("## 📄 Research Report")
                st.markdown(result["report"])

                st.download_button(
                    "📥 Download Report",
                    data=result["report"],
                    file_name=f"research_{query[:30].replace(' ', '_')}.md",
                    mime="text/markdown",
                )
            except Exception as e:
                status.update(label="❌ Error", state="error")
                st.error(f"Research failed: {str(e)}")
                st.info("Make sure OPENAI_API_KEY and TAVILY_API_KEY are set in your .env file.")

st.divider()
st.caption("Built with LangGraph, LangChain, and OpenAI")
