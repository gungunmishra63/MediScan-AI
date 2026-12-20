# Development Roadmap

## Phase 1 — Repository and environment
- [x] Create dedicated repository and initial documentation.
- [x] Add environment template and ignore rules.
- [ ] Clone locally and verify Python, Git, and Node.js.

## Phase 2 — Dataset and preprocessing
- [x] Select NIH ChestX-ray14 and document attribution/use terms.
- [x] Document multi-label class mapping and dataset limitations.
- [x] Add patient-level train/validation/test split script and integrity validation.
- [x] Add PyTorch Dataset, consistent transforms, and preprocessing tests.
- [x] Add Colab notebook for the real NIH dataset pipeline.
- [ ] Execute notebook and confirm dataset files and metadata.
- [ ] Run preprocessing and review class balance/image quality.

## Phase 3 — Deep learning
- [x] Add ResNet-18 multi-label architecture and training loop.
- [x] Add validation metrics and best-checkpoint saving.
- [ ] Train on the real dataset using GPU runtime.
- [ ] Evaluate once on held-out patient-level test split and perform error analysis.

## Phase 4 — Explainability
- [x] Implement class-specific Grad-CAM and overlay CLI.
- [x] Add tests and workflow diagrams.
- [ ] Generate and review real overlays from a trained checkpoint.

## Phase 5 — Agent workflow
- [x] Add typed LangGraph state and controlled node boundaries.
- [x] Add optional Tavily literature retrieval with retained HTTPS URLs.
- [x] Add optional Gemini evidence summarizer.
- [x] Add deterministic verification metadata and safety warnings.
- [x] Keep raw images and identifiers out of agent prompts; preserve model findings.
- [ ] Execute agent tests and validate real retrieval/model-provider behavior.

## Phase 6 — Backend and database
- [x] Add FastAPI health, image validation, and analysis endpoints.
- [x] Add lazy ResNet-18 inference adapter; fail closed when checkpoint is absent.
- [x] Add optional SQLAlchemy persistence and analysis history endpoint.
- [x] Add MySQL schema for analysis metadata, scores, and evidence.
- [x] Connect optional LangGraph workflow to the analysis endpoint.
- [x] Add SQLite persistence round-trip tests for analysis findings and evidence sources.
- [ ] Run backend unit/integration tests against a configured MySQL instance.
- [x] Return class-specific Grad-CAM overlay with analysis response (not stored with the image).
- [x] Persist and retrieve traceable agent evidence URLs and snippets.
- [ ] Persist agent explanations and verification metadata.

## Phase 7 — Frontend
- [x] Add React/Vite upload dashboard and result view.
- [x] Display model scores, agent explanation, evidence links, and warnings.
- [ ] Run production build and test API integration in a browser.
- [x] Display class-specific Grad-CAM attribution overlay in the dashboard.
- [ ] Add a dedicated persisted analysis history screen.

## Phase 8 — Quality and delivery
- [ ] Run full test suite, dependency/security checks, and end-to-end validation.
- [ ] Document reproducible results, data provenance, limitations, and deployment.
- [ ] Prepare deployment configuration without committing secrets or medical images.

**Status note:** Code scaffolding is committed, but local/GPU execution and real-data validation are still pending. Do not describe the model as trained or clinically validated.
