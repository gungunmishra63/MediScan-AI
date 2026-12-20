"""LangGraph orchestration for structured model output and literature context."""
from langgraph.graph import END, START, StateGraph
from agents.state import AnalysisState
from agents.nodes import summarize_model_output, retrieve_literature, explain_with_llm, verify_output

def build_analysis_graph():
    graph = StateGraph(AnalysisState)
    graph.add_node("summarize", summarize_model_output)
    graph.add_node("research", retrieve_literature)
    graph.add_node("explain", explain_with_llm)
    graph.add_node("verify", verify_output)
    graph.add_edge(START, "summarize")
    graph.add_edge("summarize", "research")
    graph.add_edge("research", "explain")
    graph.add_edge("explain", "verify")
    graph.add_edge("verify", END)
    return graph.compile()

def run_analysis_agents(analysis_id: str, findings: list[dict]):
    """Run the graph. The returned findings are copied unchanged from model input."""
    graph = build_analysis_graph()
    result = graph.invoke({"analysis_id": analysis_id, "findings": findings, "evidence": [], "warnings": []})
    result["findings"] = findings
    return result
