# MediScan AI — LangGraph agent workflow

## Agents / nodes
1. **Model-output summarizer** — formats the model's 14 label scores; it does not diagnose.
2. **Literature researcher** — optionally searches generic finding-label terms with Tavily and retains HTTPS-formatted URLs.
3. **Evidence explainer** — optionally uses Gemini to summarize only supplied scores and retrieved literature.
4. **Verification metadata node** — records source URL-format checks and safety checks. It does not perform claim-level entailment verification.

## Data boundary
Only structured model labels/scores enter this graph. Raw X-ray bytes, filenames, patient identifiers, and personal details are not sent to Gemini or Tavily. The original findings list is returned unchanged. If keys are absent or retrieval fails, the graph reports that fact; it does not fabricate evidence.

## Configuration
Install pip install -r agents/requirements.txt. Set GOOGLE_API_KEY and TAVILY_API_KEY in a local environment only. Never commit credentials. Optional GEMINI_MODEL defaults to gemini-2.0-flash.

## Example
    from agents.graph import run_analysis_agents
    result = run_analysis_agents("analysis-id", [{"label": "Effusion", "score": 0.42}])
    print(result["explanation"])
    print(result["verification"])

The FastAPI analysis endpoint invokes this graph when its dependencies are installed. This is an educational literature-support workflow, not a clinical decision system.
