#!/usr/bin/env bash
# ==============================================================================
# Script to download and unpack benchmark datasets for Group 2 "Spot the Glitch"
# Datasets: VideoGameQA-Bench (NeurIPS 2025), GlitchBench (CVPR 2024), RefGlitch (2026)
# ==============================================================================

set -e

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATA_DIR="${ROOT_DIR}/data"
# Override to keep large downloads elsewhere (e.g. outside a OneDrive-synced folder).
RAW_DIR="${RAW_DIR:-${DATA_DIR}/raw}"

mkdir -p "${RAW_DIR}/videogameqa"
mkdir -p "${RAW_DIR}/glitchbench"
mkdir -p "${RAW_DIR}/refglitch"
mkdir -p "${DATA_DIR}/sample_data"

echo "======================================================================"
echo "  CS440 Group 2: Dataset Setup for Spot the Glitch"
echo "======================================================================"

# 1. Generate local synthetic fixtures (always available offline)
echo "[1/4] Generating synthetic test fixtures for local testing..."
python3 -c "
import sys; sys.path.insert(0, '${ROOT_DIR}/src')
from pathlib import Path
from spot_the_glitch.datasets.synthetic_fixtures import generate_sample_fixtures
generate_sample_fixtures(Path('${DATA_DIR}/sample_data'))
print('  -> Sample data ready in data/sample_data')
"

# 2. Instructions for VideoGameQA-Bench (NeurIPS 2025)
echo ""
echo "[2/4] VideoGameQA-Bench (NeurIPS 2025)"
echo "  To download the full VideoGameQA-Bench dataset from Hugging Face:"
python3 -c "
from huggingface_hub import snapshot_download
snapshot_download(
    repo_id='taesiri/VideoGameQA-Bench',
    repo_type='dataset',
    local_dir='${RAW_DIR}/videogameqa',
    ignore_patterns=['videos/*'],  # ~31.5 GB of video this project does not use
)
"


python3 -c "
from huggingface_hub import snapshot_download
snapshot_download(
    repo_id='glitchbench/GlitchBench',
    repo_type='dataset',
    local_dir='${RAW_DIR}/glitchbench',
)
"
# 4. Instructions for RefGlitch-Bench (2026)
echo "[4/4] RefGlitch-Bench (2026)"
echo "  RefGlitch provides paired clean/glitched frames."
echo "  Place reference pairs into: ${RAW_DIR}/refglitch/"
echo "  Expected annotations: pairs.json or godot_all_1000samples.jsonl"
echo "  (asgaardlab/RefGlitch is gated: request access on Hugging Face; skip video_godot/)"
echo ""
echo "======================================================================"
echo "  Next: python3 scripts/filter_datasets.py --raw-dir \"${RAW_DIR}\" (--apply to write)"
echo "  Dataset directories prepared. Run 'make test' or 'make mock-run'."
echo "======================================================================"
