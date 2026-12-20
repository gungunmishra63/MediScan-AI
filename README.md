# MediScan AI

An educational, end-to-end medical imaging analysis platform combining deep learning, explainability, AI-assisted research, and a web application.

> **Important:** This is an educational research prototype, not a medical device. It must not be used to diagnose, treat, or rule out disease. Model outputs can be wrong and require review by qualified healthcare professionals.

## Project goals
- Build a documented chest X-ray image-classification research pipeline.
- Train and evaluate a PyTorch model reproducibly.
- Visualize model attention with Grad-CAM.
- Add a controlled LangGraph workflow for result summarization, literature retrieval, and verification.
- Expose inference through FastAPI.
- Build a React frontend and MySQL-backed analysis history.

## Run the real dataset pipeline

A Google Colab notebook is included to download the real NIH ChestX-ray14 dataset (through its Kaggle mirror), prepare patient-level splits, train the ResNet-18 baseline on a GPU, and generate Grad-CAM images from a real X-ray:

[Open the Colab notebook](https://colab.research.google.com/github/gungunmishra63/MediScan-AI/blob/main/notebooks/MediScan_AI_Real_NIH_ChestXray14_Pipeline.ipynb) · [View notebook in GitHub](notebooks/MediScan_AI_Real_NIH_ChestXray14_Pipeline.ipynb)

The dataset is not stored in GitHub. The notebook requires a Kaggle account/API token saved in Colab Secrets and enough Google Drive storage. See [NIH dataset source](https://nihcc.app.box.com/v/ChestXray-NIHCC).

## Project diagrams

**System architecture**

![MediScan AI system architecture](docs/images/project-architecture.svg)

**Grad-CAM image explanation flow**

![Grad-CAM workflow](docs/images/gradcam-workflow.svg)

## Planned architecture
```text
React / Vite frontend
        |
        v
FastAPI backend ---- MySQL (application metadata/history)
        |
        +---- PyTorch inference ---- Class scores
        |                         + Grad-CAM visualization
        |
        +---- LangGraph workflow
                  + Result summarization
                  + Literature retrieval
                  + Output verification
```

The trained model is the source of image predictions. An LLM may explain documented model outputs and summarize retrieved literature; it must never invent a diagnosis or modify model scores.

## Repository layout
```text
MediScan-AI/
├── agents/                 # LangGraph workflow and agent components
├── backend/                # FastAPI application
├── docs/                   # Architecture and development decisions
├── frontend/               # React + Vite interface
├── ml/                     # Data preparation, training, evaluation, inference
├── tests/                  # Automated tests
├── .env.example
├── .gitignore
└── README.md
```

## Development environment
Recommended baseline: Python 3.11, Node.js LTS, Git, and VS Code. Use Google Colab or Kaggle GPU for model training when local hardware is limited.

Create a Python virtual environment at the repository root (PowerShell):
```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
cd backend
pip install -r requirements.txt
```

Copy `.env.example` to `.env` and fill in local values. Never commit API keys, database passwords, patient data, or private datasets.

## Project phases
1. Repository setup and environment.
2. Dataset selection, licensing review, and preprocessing (NIH ChestX-ray14 selected; patient-level split scripts added).
3. PyTorch ResNet-18 baseline and training pipeline added; runtime training/evaluation pending dataset availability.
4. Grad-CAM explainability.
5. LangGraph research and verification workflow.
6. FastAPI services and API tests.
7. React frontend and database integration.
8. End-to-end testing, documentation, and deployment preparation.

## Responsible-use principles
- Use datasets only under terms that permit this development.
- Document provenance, labels, preprocessing, and known limitations.
- Use patient-level splits where metadata permits, to reduce data leakage.
- Report class-wise metrics and error analysis, not accuracy alone.
- Do not expose patient-identifying information in logs or screenshots.
- A benchmark result does not establish clinical safety.
