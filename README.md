<div align="center">

# 🩻 MediScan AI

### An educational chest X-ray research platform combining deep learning, explainability, and AI-assisted literature exploration.

[![Backend & Frontend CI](https://github.com/gungunmishra63/MediScan-AI/actions/workflows/app-ci.yml/badge.svg)](https://github.com/gungunmishra63/MediScan-AI/actions/workflows/app-ci.yml)
[![ML Tests](https://github.com/gungunmishra63/MediScan-AI/actions/workflows/ml-tests.yml/badge.svg)](https://github.com/gungunmishra63/MediScan-AI/actions/workflows/ml-tests.yml)
![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-ResNet--18-EE4C2C?logo=pytorch&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-Backend-009688?logo=fastapi&logoColor=white)
![React](https://img.shields.io/badge/React-Frontend-61DAFB?logo=react&logoColor=black)
![License](https://img.shields.io/badge/Project-Educational%20Research-blue)

<a href="https://medi-scan-ai-lilac-chi.vercel.app"><img src="https://img.shields.io/badge/🚀_Live_Demo-Open_MediScan_AI-6C63FF?style=for-the-badge" alt="Open MediScan AI Live Demo" /></a>\n\n**[🌐 Live Website](https://medi-scan-ai-lilac-chi.vercel.app) · [Backend health](https://mediscan-ai-hj9k.onrender.com/health) · [Open the Colab pipeline](https://colab.research.google.com/github/gungunmishra63/MediScan-AI/blob/main/notebooks/MediScan_AI_Real_NIH_ChestXray14_Pipeline.ipynb) · [Repository issues](https://github.com/gungunmishra63/MediScan-AI/issues)**

</div>

---

> [!CAUTION]
> **Research and education only — not a medical device.** MediScan AI is not intended to diagnose, treat, triage, or rule out any condition. Its outputs are experimental, may be wrong, and must not guide clinical decisions. It is not a substitute for assessment by a qualified healthcare professional.

## 🧭 Explore this project

| [Overview](#-what-is-mediscan-ai) | [Architecture](#-system-architecture) | [ML approach](#-machine-learning-approach) |
|---|---|---|
| [Project status](#-current-project-status) | [Run the pipeline](#-run-the-real-ml-pipeline) | [Local setup](#-local-development) |
| [Tests](#-tests-and-quality-checks) | [Responsible use](#-privacy-safety-and-responsible-use) | [Roadmap](#️-roadmap) |

---

## ✨ What is MediScan AI?

MediScan AI is an end-to-end research prototype for exploring multi-label chest X-ray classification. It brings together a PyTorch image model, class-specific Grad-CAM visualizations, a FastAPI service, a React dashboard, optional MySQL persistence, and optional AI-assisted literature workflows.

The project is designed to make the machine-learning workflow inspectable: from patient-level dataset splitting and model training to held-out evaluation, error analysis, and responsible presentation of model outputs.

## 🧩 Key capabilities

| Area | What is implemented |
|---|---|
| Dataset workflow | NIH ChestX-ray14 metadata handling, image indexing, patient-level train/validation/test splits, and split validation |
| Deep learning | ResNet-18 multi-label classifier with 14 output labels and BCE-with-logits training |
| Imbalance handling | Positive-class weights calculated from the training split |
| Threshold selection | Per-label F1 thresholds selected on validation predictions and frozen for test evaluation |
| Evaluation | Per-label and aggregate metrics, including ROC-AUC, average precision, precision, recall, F1, specificity, and accuracy |
| Error analysis | True/false positive and true/false negative counts, plus confusion-matrix CSV export |
| Explainability | Class-specific Grad-CAM heatmaps and image overlays |
| API | FastAPI image validation, lazy model loading, inference, and optional persistence |
| AI-assisted research | LangGraph workflow with optional literature retrieval and evidence explanation |
| Dashboard | React + Vite upload interface and evaluation-report viewer |
| Storage | Optional MySQL persistence for analysis metadata and evidence records |

## 🏗️ System architecture

![MediScan AI system architecture](docs/images/project-architecture.svg)

<p align="center"><sub>End-to-end view of the React client, FastAPI inference service, ResNet-18 model, explainability layer, and optional research integrations.</sub></p>

### Explainability preview

![Grad-CAM workflow](docs/images/gradcam-workflow.svg)

<p align="center"><sub>Grad-CAM highlights image regions that influence a selected model output. It is an attribution aid, not a clinical explanation.</sub></p>

### Analysis flow

1. A user selects a chest X-ray in the React interface.
2. FastAPI validates the image and checks that a trained checkpoint is available.
3. The ResNet-18 model produces 14 uncalibrated sigmoid scores.
4. Grad-CAM can generate a class-specific attribution overlay.
5. Optional LangGraph steps summarize the structured model output and retrieve/explain supporting literature.
6. Optional MySQL persistence stores analysis metadata, scores, and evidence metadata — not the original uploaded image.
7. The dashboard presents the result with research-use warnings.

**Important separation of responsibilities:** the trained image model is the only source of image predictions. LLM-based agents may explain structured outputs or summarize retrieved literature; they must not invent findings or change model scores. X-ray bytes, upload filenames, and patient identifiers are not sent to the agents.

## 🧠 Machine-learning approach

- **Dataset:** NIH ChestX-ray14, a public research dataset containing frontal chest X-ray images and 14 finding labels.
- **Architecture:** ResNet-18 with a 14-output classification head.
- **Task:** Multi-label classification; an image may have more than one finding label.
- **Loss:** Binary cross-entropy with logits.
- **Imbalance handling:** positive-class weights are calculated using the training split only.
- **Data splitting:** patient-level splits are used to reduce patient leakage across train, validation, and test sets.
- **Thresholds:** per-label F1 thresholds are selected using validation data only. They are frozen before test evaluation; labels without both classes in validation use the documented 0.5 fallback.
- **Explainability:** Grad-CAM is generated for a selected model output.

### Evaluation outputs

The held-out test evaluation script writes:

- `test_metrics.json` — aggregate and per-label evaluation report.
- `per_label_metrics.csv` — disease-wise metrics and selected thresholds.
- `confusion_matrix.csv` — TP, FP, TN, and FN counts for each finding.

The frontend's **Performance dashboard** can load the generated `test_metrics.json` file to display aggregate metrics, per-label comparisons, thresholds, and error counts.

> Scores are uncalibrated sigmoid outputs, not clinical probabilities. Validation-selected thresholds are research operating points, not clinical cutoffs. Grad-CAM is an attribution visualization, not proof that a finding is present.

## 📊 Current project status

| Component | Status |
|---|---|
| Repository structure, documentation, and architecture diagrams | Implemented |
| Dataset preprocessing and patient-level split validation | Implemented |
| ResNet-18 model and training pipeline | Implemented |
| Validation threshold selection and held-out evaluation code | Implemented |
| Grad-CAM implementation and tests | Implemented |
| FastAPI backend and API tests | Implemented |
| React upload and evaluation dashboards | Implemented |
| Optional LangGraph, Gemini, and Tavily integrations | Implemented as optional workflows |
| MySQL schema and optional persistence | Implemented |
| GitHub Actions backend/frontend and ML test workflows | Passing |
| NIH ChestX-ray14 download and verification | **Completed** — 112,120 PNG images and metadata verified in Colab |
| Patient-level train/validation/test split | **Completed** — 78,074 / 17,610 / 16,436 images; patient separation checks passed |
| ResNet-18 training | **Completed** — 3-epoch baseline training run |
| Held-out evaluation artifacts | **Generated** — test metrics, per-label metrics, and confusion-matrix CSV |
| Grad-CAM examples | **Generated** — heatmap and overlay artifacts saved |
| Trained checkpoint | **Saved** — `resnet18_best.pt` (42.74 MB) in Google Drive; intentionally not committed to Git |
| Live backend inference | **Pending** — checkpoint still needs to be configured on the Render service and verified end-to-end |

The trained weights and experiment artifacts are retained in Google Drive rather than this repository to avoid committing large binary files. The deployed API must not be considered model-ready until `/health` reports `model_loaded: true` and a real upload test succeeds.

## 🚀 Run the real ML pipeline

A Google Colab notebook is provided for the data and GPU-dependent steps.

**[Open MediScan AI — Real NIH ChestX-ray14 Colab Pipeline](https://colab.research.google.com/github/gungunmishra63/MediScan-AI/blob/main/notebooks/MediScan_AI_Real_NIH_ChestXray14_Pipeline.ipynb)**

The notebook was run in Google Colab with a GPU runtime. The completed run:
1. Downloaded and verified 112,120 NIH ChestX-ray14 PNG images and the metadata CSV.
2. Created patient-separated train, validation, and test splits (78,074 / 17,610 / 16,436 images).
3. Trained a ResNet-18 baseline for 3 epochs.
4. Generated held-out test metrics and per-label evaluation files.
5. Generated Grad-CAM heatmap and overlay examples.
6. Saved the 42.74 MB `resnet18_best.pt` checkpoint and experiment artifacts to Google Drive.

The checkpoint is not stored in GitHub. Configure it on the backend host as a private deployment artifact before expecting live predictions.

**You will need:** a Kaggle account and API token configured in Colab Secrets, sufficient Google Drive storage, and a suitable Colab GPU runtime. The dataset is not included in this repository.

Dataset information: [NIH ChestX-ray14](https://nihcc.app.box.com/v/ChestXray-NIHCC).

## 💻 Local development

### Prerequisites

- Python 3.11 recommended
- Node.js LTS and npm
- Git
- MySQL 8+ only if you want database persistence
- A trained checkpoint only if you want real model inference

### 1. Clone the repository

```bash
git clone https://github.com/gungunmishra63/MediScan-AI.git
cd MediScan-AI
```

### 2. Set up the backend

**Windows PowerShell**

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r backend/requirements.txt
pip install -r ml/requirements.txt
pip install -r ml/requirements-training.txt
```

**macOS / Linux**

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r backend/requirements.txt
pip install -r ml/requirements.txt
pip install -r ml/requirements-training.txt
```

Create your local environment file from the example:

```bash
cp .env.example .env
```

On Windows PowerShell, use:

```powershell
Copy-Item .env.example .env
```

Keep real credentials in `.env` only. Never commit API keys or secrets.

Start the API from the repository root:

```bash
uvicorn app.main:app --app-dir backend --reload
```

- API health: [http://127.0.0.1:8000/health](http://127.0.0.1:8000/health)
- Interactive API docs: [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)

Without a trained checkpoint configured through `MODEL_PATH`, the analysis endpoint returns `MODEL_UNAVAILABLE`. This is expected until the real training pipeline has produced a checkpoint.

### 3. Start the frontend

Open a second terminal:

```bash
cd frontend
npm install
npm run dev
```

Vite serves the frontend locally. The default API base URL is `http://127.0.0.1:8000`; set `VITE_API_BASE_URL` if your backend runs elsewhere.

### 4. Optional MySQL persistence

1. Create a MySQL database and user.
2. Apply `database/schema/001_initial.sql`.
3. Set `DATABASE_URL` in your local `.env`.
4. Restart the backend.

Database persistence is optional. Without it, the application can be developed without saved analysis history. Do not apply migration scripts blindly on top of a schema that already contains the same columns.

### 5. Optional AI-assisted research integrations

Install the optional agent dependencies:

```bash
pip install -r agents/requirements.txt
```

Configure `GOOGLE_API_KEY` and/or `TAVILY_API_KEY` in your local `.env` to enable the corresponding optional provider steps. The application should continue to report skipped or unavailable provider steps rather than fabricate evidence when credentials are absent.

## 🧪 Tests and quality checks

Run backend tests:

```bash
PYTHONPATH=backend pytest -q backend/tests
```

Run ML, preprocessing, evaluation, and Grad-CAM tests:

```bash
python -m pytest ml/tests -q
```

Build the frontend:

```bash
cd frontend
npm install
npm run build
```

GitHub Actions runs backend tests, the frontend production build, and ML/Grad-CAM tests on pushes and pull requests to `main`.

## 🗂️ Repository structure

```text
MediScan-AI/
├── .github/workflows/     # Automated CI workflows
├── agents/                # LangGraph state, nodes, and workflow
├── backend/               # FastAPI application, services, and tests
├── database/schema/       # MySQL schema scripts
├── docs/                  # Dataset, architecture, and project docs
├── frontend/              # React + Vite application and dashboard
├── ml/
│   ├── data/               # NIH dataset interface and data notes
│   ├── evaluation/         # Test metrics and threshold selection
│   ├── explainability/     # Grad-CAM implementation and utilities
│   ├── models/             # ResNet-18 model
│   ├── preprocessing/      # Image transforms and patient splits
│   ├── tests/              # ML and evaluation tests
│   └── training/           # Model training pipeline
└── notebooks/              # Google Colab real-data pipeline
```

## 🔐 Privacy, safety, and responsible use

- Do not commit datasets, trained weights, local environment files, or API credentials.
- Respect the NIH dataset's terms, provenance, and attribution requirements.
- Use patient-level splits to reduce data leakage.
- Avoid sending image bytes, upload filenames, or patient identifiers to external AI providers.
- Treat model scores as uncalibrated research outputs, not clinical probabilities.
- Treat Grad-CAM as a model-attribution aid, not a clinical explanation.
- Do not use the project for diagnosis, treatment, triage, or clinical decision-making.
- Any real-world medical use would require extensive independent validation, governance, and qualified clinical oversight.

## 🗺️ Roadmap

- [x] Download and verify the NIH ChestX-ray14 dataset in Colab (112,120 images).
- [x] Create patient-separated train, validation, and test splits.
- [x] Train the ResNet-18 baseline and save the checkpoint outside Git.
- [x] Generate held-out evaluation files and Grad-CAM examples.
- [ ] Configure the trained checkpoint on Render and verify `model_loaded: true`.
- [ ] Run an end-to-end upload test from the deployed React frontend.
- [ ] Review per-label metrics and document numeric results from the saved test report.
- [ ] Validate optional database and AI-provider integrations with safe sample data.

## 🙌 Acknowledgements

- [NIH Clinical Center — ChestX-ray14 dataset](https://nihcc.app.box.com/v/ChestXray-NIHCC)
- [PyTorch](https://pytorch.org/) and [Torchvision](https://pytorch.org/vision/stable/index.html)
- [FastAPI](https://fastapi.tiangolo.com/)
- [React](https://react.dev/) and [Vite](https://vite.dev/)
- [LangGraph](https://www.langchain.com/langgraph)

---

<div align="center">

**Built as an educational AI/ML and full-stack research project by [Gungun Mishra](https://github.com/gungunmishra63).**

If you find the project useful, consider giving the repository a ⭐.

</div>
