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
- [x] Add a Google Colab notebook that downloads the real NIH ChestX-ray14 dataset from its Kaggle mirror and runs the project pipeline.
- [ ] Execute the notebook with Kaggle credentials and confirm all 112,120 images and metadata are present.
- [ ] Run preprocessing after the dataset is downloaded.
- [ ] Review class balance and image quality.

## Phase 3 — Deep learning
- [x] Add ResNet-18 multi-label baseline architecture.
- [x] Add BCEWithLogitsLoss training loop and reproducible seed handling.
- [x] Add validation metrics and best-checkpoint saving.
- [ ] Run training after the dataset and runtime are available.
- [ ] Evaluate once on the held-out test split and perform error analysis.
- [ ] Track experiments and keep model artifacts out of Git.

## Phase 4 — Explainability
- [x] Implement class-specific Grad-CAM for the ResNet-18 final convolutional block.
- [x] Add image overlay generation and a command-line tool that saves input, heatmap, and overlay PNGs.
- [x] Add unit tests for heatmap normalization and overlay dimensions.
- [x] Add architecture and Grad-CAM workflow SVG diagrams to the documentation.
- [x] Document that heatmaps are model-attribution visualizations, not proof of pathology.
- [ ] Run the tests and generate real sample overlays after the dataset and trained checkpoint are available.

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
