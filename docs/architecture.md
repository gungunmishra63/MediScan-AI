# MediScan AI — System Architecture

## Scope
The initial research use case is multi-label chest X-ray image classification using NIH ChestX-ray14. The application is an educational research prototype, not a clinical decision system.

## Components
| Component | Responsibility |
|---|---|
| React + Vite | Image selection, upload, result and evidence presentation |
| FastAPI | Upload validation, inference orchestration, optional agent orchestration and persistence |
| PyTorch ResNet-18 | 14 independent finding scores; checkpoint required for inference |
| Grad-CAM | Class-specific model-attribution heatmap for supported trained checkpoints |
| LangGraph | Structured output summary, literature retrieval, evidence explanation, verification |
| Tavily | Optional literature search; generic finding labels only |
| Gemini | Optional explanation of supplied model outputs and retrieved evidence; never image diagnosis |
| MySQL / SQLAlchemy | Optional minimal analysis metadata, scores, and history |

## Request flow
1. React submits a JPEG/PNG image to POST /api/v1/analyses.
2. FastAPI validates MIME type, file size, image integrity, and dimensions.
3. Inference adapter loads the trained ResNet checkpoint lazily and applies the training-consistent transform.
4. ResNet returns 14 logits; the API reports sigmoid-transformed scores as uncalibrated values.
5. Optional LangGraph workflow receives only structured label/score data, not image bytes, filename, or patient identifiers.
6. Tavily may retrieve generic literature; Gemini may summarize only supplied model outputs and evidence.
7. Verification records source URL and safety checks; original model findings remain separate and unchanged.
8. If DATABASE_URL is configured, SQLAlchemy stores the image SHA-256, status, findings, retrieved evidence snippets/URLs, and agent explanation/verification metadata; upload filenames and image bytes are not stored.
9. API returns model scores, a class-specific Grad-CAM overlay (when available), optional agent explanation, evidence links, and limitations.

## API
- GET /health
- POST /api/v1/analyses
- GET /api/v1/analyses/{analysis_id} (database required)
- GET /docs

## Safety and privacy boundaries
- Not clinically validated; never use for diagnosis, treatment, or triage.
- Sigmoid scores are not calibrated clinical probabilities.
- LLMs must not diagnose from images, invent findings, recommend treatment, or alter model scores.
- Agent prompts must not contain raw images, filenames, or patient-identifying details.
- Retrieved sources must retain traceable HTTPS URLs.
- Do not log image contents or credentials; avoid storing image bytes or direct patient identifiers.
- Grad-CAM is an attribution visualization, not evidence that a finding exists.

## Evaluation
Use patient-level splits. Report class-wise precision/recall/F1, confusion matrices, ROC-AUC where appropriate, threshold behavior, calibration analysis, error analysis, and dataset-shift limitations.

## Visual diagrams
![MediScan AI system architecture](images/project-architecture.svg)

![Grad-CAM workflow](images/gradcam-workflow.svg)
