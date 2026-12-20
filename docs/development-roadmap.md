# Development Roadmap

## Phase 1 — Repository and environment
- [x] Create dedicated repository.
- [x] Add overview, architecture, safe environment template, and ignore rules.
- [ ] Clone locally and create Python virtual environment.
- [ ] Verify Python, Git, and Node.js.

## Phase 2 — Dataset and preprocessing
- [x] Select NIH ChestX-ray14 and document attribution/use terms.
- [x] Document multi-label class mapping and dataset limitations.
- [x] Add patient-level train/validation/test split script.
- [x] Add split integrity and optional image existence validation.
- [x] Document local dataset layout; keep raw data outside Git.
- [x] Add PyTorch multi-label Dataset and consistent image transforms.
- [x] Add unit tests for label parsing and patient split isolation.
- [ ] Run preprocessing after the dataset is available locally.
- [ ] Review class balance and image quality.

## Phase 3 — Deep learning
- [x] Add ResNet-18 multi-label baseline architecture.
- [x] Add BCEWithLogitsLoss training loop and reproducible seed handling.
- [x] Add validation metrics and best-checkpoint saving.
- [ ] Run training after the dataset and runtime are available.
- [ ] Evaluate once on the held-out test split and perform error analysis.
- [ ] Track experiments and keep model artifacts out of Git.

## Phase 4 — Explainability
- Implement Grad-CAM for the selected architecture.
- Validate overlay alignment.
- Explain that heatmaps are model-attribution visualizations, not proof of pathology.

## Phase 5 — Agent workflow
- Define typed state and controlled tool boundaries.
- Retrieve literature with source URLs.
- Verify generated text and reject unsupported claims.
- Keep LLM text separate from model predictions.

## Phase 6 — Backend and database
- Implement FastAPI routes, validation, inference, and orchestration.
- Design MySQL schema for minimal application metadata.
- Add unit and integration tests.

## Phase 7 — Frontend
- Build upload and result views.
- Display scores, limitations, and optional Grad-CAM.
- Add history after API/database contracts stabilize.

## Phase 8 — Quality and delivery
- Run tests and security checks.
- Document setup, data provenance, limitations, and reproducibility.
- Prepare deployment configuration without committing secrets.
