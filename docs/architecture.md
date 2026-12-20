# MediScan AI — Initial Architecture

## Scope
The initial research use case is chest X-ray image classification. Confirm the dataset, license/terms, labels, patient grouping metadata, and task definition before training.

## Component responsibilities
| Component | Responsibility |
|---|---|
| React frontend | Image selection, upload, and result presentation |
| FastAPI backend | Validation and API orchestration |
| ML inference | Training-consistent preprocessing and model scores |
| Explainability | Grad-CAM visualization for the chosen architecture |
| LangGraph | Structured summarization, evidence retrieval, and verification |
| MySQL | Application metadata and analysis history |

## Data flow
1. Frontend submits an image.
2. Backend validates size, type, and image readability.
3. ML service applies training-consistent preprocessing.
4. Model returns scores for documented classes.
5. Explainability module optionally creates a Grad-CAM overlay.
6. Agent workflow receives structured model output and permitted context.
7. Backend returns results with clear limitations.
8. Minimal application metadata may be persisted.

## Safety boundaries
- Not clinically validated; never use for clinical decision-making.
- Model scores are not automatically calibrated probabilities.
- LLMs must not diagnose from images, invent findings, or alter model scores.
- Retrieved sources must retain traceable URLs and metadata.
- Handle unsupported, low-quality, and out-of-distribution inputs explicitly.
- Avoid storing image bytes or patient-identifying details in logs.

## Initial API candidates
- `GET /health`
- `POST /api/v1/analyses`
- `GET /api/v1/analyses/{analysis_id}`

Schemas, limits, and error responses will be defined with implementation.

## Evaluation
Use patient-level splits where feasible. Report class-wise precision/recall/F1, confusion matrix, ROC-AUC where appropriate, threshold behavior, error analysis, and dataset-shift limitations.


## Visual architecture
![MediScan AI system architecture](images/project-architecture.svg)

## Grad-CAM flow
![Grad-CAM workflow](images/gradcam-workflow.svg)
