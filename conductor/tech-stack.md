# Tech Stack & System Architecture

## Core Languages & Libraries

- **Language:** Python 3.10+
- **Interactive Notebook Environment:** Jupyter Notebook ([`CS440_Group2_Final_Project.ipynb`](../CS440_Group2_Final_Project.ipynb))
- **Feature Extraction & ML Baseline:** PyTorch (`torch`), HuggingFace Transformers (`AutoModel`/`AutoProcessor` for `openai/clip-vit-base-patch32` & `google/siglip-base-patch16-224` + 1280-dim multi-backbone fusion), Scikit-Learn (`LogisticRegression` linear probe + 5-fold CV calibration), NumPy, Pandas, Pillow
- **Multimodal VLM Integrations:** Google Gemini (`google-generativeai` / REST), OpenAI (`openai`), Anthropic Claude (`anthropic`), Offline Deterministic Mock VLM (`MockVLMDetector`)
- **Experiment Tracking & GenAI Tracing:** Local SQLite MLflow (`mlflow`, `mlruns/mlflow.db`) with opt-in `CHAIN`/`TOOL`/`LLM` span tracing
- **Visualization & LaTeX Export:** Matplotlib (`visualizer.py`) with Semantic Versioning (`v1.3.0_*`) and prose-free `IEEEtran` scaffold (`reports/paper/main.tex`)
- **Quality Assurance & Testing:** `pytest`, `pytest-cov`, `VisualQAOracleFSM` (Finite State Machine), `MutationTestingHarness` (Fault-Injection Mutation Testing), `ruff` linter, and `.githooks/pre-commit`

## Benchmark Datasets
- **VideoGameQA-Bench** (NeurIPS 2025)
- **GlitchBench** (CVPR 2024)
- **RefGlitch-Bench** (2026)
- **Built-in Synthetic Fixtures** (`data/sample_data/` — 7 deterministic fixtures across `clean`, `clipping`, `animation_pose`, `texture`, `ui`)
