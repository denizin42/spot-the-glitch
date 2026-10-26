# Tech Stack & System Architecture

## Core Languages & Libraries
- **Language:** Python 3.10+
- **Interactive Notebook Environment:** Jupyter Notebook ([`CS440_Group2_Final_Project.ipynb`](../CS440_Group2_Final_Project.ipynb))
- **Feature Extraction & ML Baseline:** PyTorch (`torch`), OpenCLIP (`open-clip-torch`), Scikit-Learn (`LogisticRegression` linear probe), NumPy, Pandas, Pillow
- **Multimodal VLM Integrations:** Google Gemini (`google-generativeai`), OpenAI (`openai`), Offline Deterministic Mock VLM (`MockVLMDetector`)
- **Visualization & LaTeX Export:** Matplotlib (`visualizer.py`) with Semantic Versioning (`v0.2.0_*`)
- **Quality Assurance & Testing:** `pytest`, `pytest-cov`, `VisualQAOracleFSM` (Finite State Machine), `MutationTestingHarness` (Fault-Injection Mutation Testing), `ruff` linter, and `.githooks/pre-commit`

## Benchmark Datasets
- **VideoGameQA-Bench** (NeurIPS 2025)
- **GlitchBench** (CVPR 2024)
- **RefGlitch-Bench** (2026)
- **Built-in Synthetic Fixtures** (`data/sample_data/` — 7 deterministic fixtures across `clean`, `clipping`, `animation_pose`, `texture`, `ui`)
