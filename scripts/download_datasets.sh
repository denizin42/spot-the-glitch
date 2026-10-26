#!/usr/bin/env bash
# ==============================================================================
# Script to download and unpack benchmark datasets for Group 2 "Spot the Glitch"
# Datasets: VideoGameQA-Bench (NeurIPS 2025), GlitchBench (CVPR 2024), RefGlitch (2026)
# ==============================================================================

set -e

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATA_DIR="${ROOT_DIR}/data"

mkdir -p "${DATA_DIR}/raw/videogameqa"
mkdir -p "${DATA_DIR}/raw/glitchbench"
mkdir -p "${DATA_DIR}/raw/refglitch"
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
echo "    pip install huggingface_hub"
echo "    huggingface-cli download taesiri/VideoGameQA-Bench --local-dir ${DATA_DIR}/raw/videogameqa"
echo ""

# 3. Instructions for GlitchBench (CVPR 2024)
echo "[3/4] GlitchBench (CVPR 2024)"
echo "  GlitchBench repository: https://github.com/m-adamm/GlitchBench"
echo "  Clone or download images to: ${DATA_DIR}/raw/glitchbench/images/"
echo "  Note: Official benchmark labels are withheld on the test split for leaderboard evaluation."
echo ""

# 4. Instructions for RefGlitch-Bench (2026)
echo "[4/4] RefGlitch-Bench (2026)"
echo "  RefGlitch provides paired clean/glitched frames."
echo "  Place reference pairs into: ${DATA_DIR}/raw/refglitch/"
echo "  Expected JSON: ${DATA_DIR}/raw/refglitch/pairs.json"
echo ""
echo "======================================================================"
echo "  Dataset directories prepared. Run 'make test' or 'make mock-run'."
echo "======================================================================"
