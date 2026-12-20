# MediScan AI

An educational, end-to-end medical imaging analysis platform combining deep learning, explainability, AI-assisted literature research, and a web application.

> **Important:** This is an educational research prototype, not a medical device. It must not be used to diagnose, treat, triage, or rule out disease. Model outputs can be wrong and require review by qualified healthcare professionals.

## Current implementation
- NIH ChestX-ray14 patient-level preprocessing and ResNet-18 multi-label training pipeline, including train-only class-imbalance weights.
- Validation-only per-label F1 threshold selection, held-out test evaluation, and per-disease confusion-matrix/error-count exports.
- React model-performance dashboard for aggregate metrics, disease-wise comparison, thresholds, and TP/FP/TN/FN counts.
- Class-specific Grad-CAM implementation and image overlay utility.
- FastAPI backend with upload validation, lazy trained-model inference, class-specific Grad-CAM response, optional SQLAlchemy persistence, and analysis history endpoint.
- LangGraph workflow with structured model-output summarization, optional Tavily literature retrieval, optional Gemini explanation, and a verification node.
- React + Vite upload dashboard with result, evidence, and warning panels.
- MySQL schema and persistence for analysis metadata, model scores, traceable evidence URLs/snippets, and agent explanation/verification metadata.

**Important execution status:** Code scaffolding is committed, but it has not been run end-to-end in this environment. The real NIH dataset has not yet been downloaded and the model has not been trained. Backend tests, frontend production build, and ML/Grad-CAM tests passed in GitHub Actions; live-data inference and provider/database integration still need runtime validation. The API intentionally returns MODEL_UNAVAILABLE instead of fake scores until a trained checkpoint exists.

## Run the real dataset pipeline

A Google Colab notebook is included to download the real NIH ChestX-ray14 dataset (through its Kaggle mirror), prepare patient-level splits, train the ResNet-18 baseline on a GPU, and generate Grad-CAM images from a real X-ray:

[Open the Colab notebook](https://colab.research.google.com/github/gungunmishra63/MediScan-AI/blob/main/notebooks/MediScan_AI_Real_NIH_ChestXray14_Pipeline.ipynb) · [View notebook in GitHub](notebooks/MediScan_AI_Real_NIH_ChestXray14_Pipeline.ipynb)

The dataset is not stored in GitHub. The notebook requires a Kaggle account/API token saved in Colab Secrets and enough Google Drive storage. See [NIH dataset source](https://nihcc.app.box.com/v/ChestXray-NIHCC).

## Model training and evaluation

After the Colab notebook has created patient-level `train.csv`, `validation.csv`, and `test.csv` splits and trained a checkpoint, the following scripts are available from the repository root:

1. Training uses only the training split to calculate positive-class weights and validation loss to select the best checkpoint.
2. After checkpoint selection, per-label F1 thresholds are selected using validation predictions and saved inside the checkpoint. Labels without both classes in validation fall back to 0.5.
3. The held-out test script applies those frozen thresholds once and writes `test_metrics.json`, `per_label_metrics.csv`, and `confusion_matrix.csv` under `ml/artifacts/evaluation/`.
4. Load `test_metrics.json` into the frontend's Performance dashboard to inspect the real evaluation report.

Example training command (after dataset download and split preparation):

```bash
python -m ml.training.train_baseline \
  --splits-dir ml/data/splits \
  --image-root /path/to/nih/images \
  --output-dir ml/artifacts \
  --epochs 5 \
  --batch-size 16
```

Example test evaluation command:

```bash
python -m ml.evaluation.evaluate_test_set \
  --splits-dir ml/data/splits \
  --image-root /path/to/nih/images \
  --checkpoint ml/artifacts/resnet18_best.pt \
  --output-dir ml/artifacts/evaluation
```

Thresholds are research operating points, not clinical cutoffs. ROC-AUC and average precision are threshold-independent ranking metrics. The test set must never be used to tune thresholds or select a model. See [evaluation documentation](ml/evaluation/README.md).

## Project diagrams
**System architecture**

![MediScan AI system architecture](docs/images/project-architecture.svg)

**Grad-CAM workflow**

![Grad-CAM workflow](docs/images/gradcam-workflow.svg)

## Architecture
    React / Vite frontend
            |
            v
    FastAPI backend -------- MySQL (optional metadata/history)
            |
            +---- PyTorch ResNet-18 ---- 14 model scores
            |                         + Grad-CAM (trained checkpoint required)
            |
            +---- LangGraph workflow
                      + Output summarizer
                      + Tavily literature retrieval (optional key)
                      + Gemini explanation (optional key)
                      + Verification node

The trained model is the source of image predictions. LLMs can explain documented model outputs and summarize retrieved literature; they must never invent diagnoses or modify model scores.

## Repository layout
    MediScan-AI/
    ├── agents/                 # LangGraph state, nodes, and graph
    ├── backend/                # FastAPI app, inference adapter, persistence, tests
    ├── database/               # MySQL schema and notes
    ├── docs/                   # Architecture and development decisions
    ├── frontend/               # React + Vite dashboard
    ├── ml/                     # Data preparation, training, explainability
    ├── notebooks/              # Real NIH dataset Colab pipeline
    └── .env.example

## Local development (from repository root)

Recommended: Python 3.11 and Node.js LTS.

### Backend
    py -3.11 -m venv .venv
    .\.venv\Scripts\Activate.ps1
    python -m pip install --upgrade pip
    pip install -r backend/requirements.txt
    pip install -r ml/requirements.txt
    pip install -r ml/requirements-training.txt
    uvicorn app.main:app --app-dir backend --reload

Open http://127.0.0.1:8000/docs. Until MODEL_PATH points to the trained checkpoint, upload requests return HTTP 503 with MODEL_UNAVAILABLE.

### Optional database
Run database/schema/001_initial.sql against MySQL 8+, then set DATABASE_URL in a local .env. The API creates missing ORM tables at startup when DATABASE_URL is set. Without it, inference can run but analysis history is disabled.

### Optional AI agents
    pip install -r agents/requirements.txt

Set GOOGLE_API_KEY and TAVILY_API_KEY in a local .env to enable Gemini explanation and Tavily literature retrieval. If keys are absent, the workflow reports that those steps were skipped. Never commit .env or API keys.

### Frontend
In a second terminal:
    cd frontend
    npm install
    npm run dev

The Vite app uses http://127.0.0.1:8000 by default. Set VITE_API_BASE_URL if the backend is hosted elsewhere.

## Important API routes
- GET /health — model and database readiness.
- POST /api/v1/analyses — validate image, run model, optionally run agents, and optionally persist.
- GET /api/v1/analyses/{analysis_id} — retrieve persisted analysis (requires configured database).
- GET /docs — interactive OpenAPI documentation.

## Responsible-use principles
- Use datasets only under their applicable terms and attribution requirements.
- Document provenance, labels, preprocessing, and known limitations.
- Use patient-level splits to reduce data leakage.
- Report class-wise metrics and error analysis, not accuracy alone.
- Do not expose patient-identifying information in logs or agent prompts.
- Model scores are uncalibrated and are not clinical probabilities.
- Grad-CAM is an attribution visualization, not proof of pathology.
- A benchmark result does not establish clinical safety.
