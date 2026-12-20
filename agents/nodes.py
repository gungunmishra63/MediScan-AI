"""Small, auditable agent nodes. Model scores remain immutable input data."""
from __future__ import annotations
import os
from typing import Any
from agents.state import AnalysisState

DISCLAIMER = "Research-only explanation. Model scores are uncalibrated and are not a diagnosis."

def summarize_model_output(state: AnalysisState) -> dict[str, Any]:
    findings = state.get("findings", [])
    ordered = sorted(findings, key=lambda item: float(item.get("score", 0.0)), reverse=True)
    selected = ordered[:5]
    lines = [f"The model assigned an uncalibrated sigmoid score of {float(item.get('score', 0.0)):.3f} to {item.get('label', 'an unspecified label')}." for item in selected]
    return {"explanation": " ".join(lines) if lines else "No model output was supplied.", "warnings": [DISCLAIMER]}

def retrieve_literature(state: AnalysisState) -> dict[str, Any]:
    labels = [str(item.get("label", "")) for item in state.get("findings", [])[:5] if item.get("label")]
    if not labels:
        return {"evidence": [], "warnings": state.get("warnings", []) + ["Literature search skipped: no model labels were provided."]}
    if not os.getenv("TAVILY_API_KEY"):
        return {"evidence": [], "warnings": state.get("warnings", []) + ["Literature search not run because TAVILY_API_KEY is not configured."]}
    try:
        from langchain_community.tools.tavily_search import TavilySearchResults
        search = TavilySearchResults(max_results=5, search_depth="advanced")
        # Only generic dataset label names are sent; never send uploaded image data or user identifiers.
        results = search.invoke({"query": "peer reviewed chest radiograph research " + " ".join(labels)})
        evidence = []
        for item in results:
            url = item.get("url")
            if url and url.startswith("https://"):
                evidence.append({"title": item.get("title", "Untitled source"), "url": url, "content": item.get("content", ""), "score": float(item.get("score", 0.0))})
        return {"evidence": evidence}
    except Exception as exc:
        return {"evidence": [], "warnings": state.get("warnings", []) + [f"Literature retrieval unavailable: {type(exc).__name__}."]}

def explain_with_llm(state: AnalysisState) -> dict[str, Any]:
    if not os.getenv("GOOGLE_API_KEY"):
        return {"warnings": state.get("warnings", []) + ["LLM explanation skipped because GOOGLE_API_KEY is not configured."]}
    evidence = state.get("evidence", [])
    if not evidence:
        return {"warnings": state.get("warnings", []) + ["LLM explanation skipped because no retrievable sources were available."]}
    try:
        from langchain_google_genai import ChatGoogleGenerativeAI
        from langchain_core.messages import HumanMessage, SystemMessage
        llm = ChatGoogleGenerativeAI(model=os.getenv("GEMINI_MODEL", "gemini-2.0-flash"), temperature=0)
        prompt_data = {"findings": state.get("findings", []), "sources": [{"title": x.get("title"), "url": x.get("url"), "content": x.get("content", "")[:2500]} for x in evidence]}
        response = llm.invoke([
            SystemMessage(content="You are an educational literature summarizer, not a clinician. Do not diagnose, infer findings from images, recommend treatment, triage, or change/recalculate any model score. Explain only what the supplied model labels and supplied literature say. Distinguish model outputs from published research. Cite only supplied source URLs. If evidence is insufficient, say so. Keep it concise."),
            HumanMessage(content=str(prompt_data)),
        ])
        return {"explanation": str(response.content)}
    except Exception as exc:
        return {"warnings": state.get("warnings", []) + [f"LLM explanation unavailable: {type(exc).__name__}."]}

def verify_output(state: AnalysisState) -> dict[str, Any]:
    evidence = state.get("evidence", [])
    valid_sources = [item for item in evidence if str(item.get("url", "")).startswith("https://")]
    explanation = state.get("explanation", "")
    return {"verification": {"source_url_format_check": bool(valid_sources), "claim_level_verification": False, "source_count": len(valid_sources), "checks": ["No image bytes or patient identifiers are passed to agents.", "Only HTTPS-formatted source URLs are retained.", "Original model findings and scores are preserved separately.", "Claim-level entailment has NOT been independently verified."]}, "warnings": state.get("warnings", []) + ["This node checks source URL format only; it does not prove that every generated claim is supported by a source."] + ([] if valid_sources else ["No HTTPS literature sources are attached; treat any explanation as model-output-only."])}
