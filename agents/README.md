# Agent Workflow

The planned LangGraph workflow operates on structured model results and retrieved evidence.

1. Summarize the model's documented output without changing it.
2. Retrieve relevant literature and preserve source metadata.
3. Verify generated text against available evidence and include limitations.

The agent layer is not a diagnostic authority. It must not infer image findings independently, invent citations, or override model results.
