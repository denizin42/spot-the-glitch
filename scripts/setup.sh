#!/usr/bin/env bash
# ==============================================================================
# CS 440 Group 2 — Spot the Glitch: Quick Setup & Onboarding Script
# Targets: macOS / Linux (WSL2 / bash / zsh)
# Usage: ./scripts/setup.sh [agent_name]
#   agent_name (optional): claude | gemini | codex | cursor | copilot | none
# ==============================================================================
set -euo pipefail

BOLD="\033[1m"
GREEN="\033[0;32m"
BLUE="\033[0;34m"
YELLOW="\033[0;33m"
CYAN="\033[0;36m"
RED="\033[0;31m"
NC="\033[0m"

AGENT_CHOICE="${1:-}"

echo -e "${BLUE}${BOLD}======================================================================${NC}"
echo -e "${BLUE}${BOLD}   CS 440 Group 2 — Spot the Glitch: Environment Setup & Onboarding   ${NC}"
echo -e "${BLUE}${BOLD}======================================================================${NC}"

# 1. Check Python version (>= 3.10)
echo -e "\n${CYAN}[1/5] Checking Python environment...${NC}"
if command -v python3 >/dev/null 2>&1; then
    PY_CMD="python3"
elif command -v python >/dev/null 2>&1; then
    PY_CMD="python"
else
    echo -e "${RED}Error: Python is not installed. Please install Python 3.10 or newer.${NC}"
    exit 1
fi

PY_VER=$($PY_CMD -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')")
echo -e "Detected Python version: ${BOLD}${PY_VER}${NC} ($PY_CMD)"

MAJOR=$($PY_CMD -c "import sys; print(sys.version_info.major)")
MINOR=$($PY_CMD -c "import sys; print(sys.version_info.minor)")
if [ "$MAJOR" -lt 3 ] || { [ "$MAJOR" -eq 3 ] && [ "$MINOR" -lt 10 ]; }; then
    echo -e "${RED}Error: Python 3.10+ required. Found $PY_VER.${NC}"
    exit 1
fi

# 2. Virtual environment check or creation
echo -e "\n${CYAN}[2/5] Setting up virtual environment (.venv)...${NC}"
if [ ! -d ".venv" ]; then
    echo "Creating virtual environment at .venv..."
    $PY_CMD -m venv .venv
    echo -e "${GREEN}✓ Created virtual environment in .venv${NC}"
else
    echo -e "${GREEN}✓ Existing .venv found.${NC}"
fi

# Activate virtual environment
# shellcheck disable=SC1091
source .venv/bin/activate
echo -e "Active environment Python: ${BOLD}$(which python)${NC}"

# Upgrade pip
python -m pip install --upgrade pip >/dev/null 2>&1 || true

# 3. Install dependencies in editable mode
echo -e "\n${CYAN}[3/5] Installing spot-the-glitch in editable mode with VLM, dev, & MLflow dependencies...${NC}"
pip install -e ".[vlm,dev,tracking]"

# 4. Configure Git Pre-Commit Hooks
echo -e "\n${CYAN}[4/5] Configuring Git pre-commit hooks...${NC}"
git config core.hooksPath .githooks
chmod +x .githooks/pre-commit
echo -e "${GREEN}✓ Configured .githooks/pre-commit (enforces AST checks, Ruff, SemVer, and CS 440 academic integrity)${NC}"

# Create .env from template if missing
if [ ! -f ".env" ] && [ -f ".env.example" ]; then
    cp .env.example .env
    echo -e "${GREEN}✓ Created .env template from .env.example${NC}"
fi

# 5. Preferred AI Agent Configuration & Verification
echo -e "\n${CYAN}[5/5] Configuring AI Coding Agent Guide...${NC}"

if [ -z "$AGENT_CHOICE" ]; then
    echo "Which AI coding agent or IDE do you primarily use?"
    echo "  1) Claude Code (Anthropic CLI / Claude Desktop)"
    echo "  2) Google Gemini (Gemini CLI / Antigravity)"
    echo "  3) OpenAI Codex / ChatGPT (codex CLI / OpenAI agent)"
    echo "  4) Cursor IDE"
    echo "  5) VS Code + GitHub Copilot"
    echo "  6) Standard setup (No AI agent-specific setup)"
    read -rp "Select [1-6] (default: 1): " USER_INPUT
    case "$USER_INPUT" in
        2) AGENT_CHOICE="gemini" ;;
        3) AGENT_CHOICE="codex" ;;
        4) AGENT_CHOICE="cursor" ;;
        5) AGENT_CHOICE="copilot" ;;
        6) AGENT_CHOICE="none" ;;
        *) AGENT_CHOICE="claude" ;;
    esac
fi

echo ""
case "$AGENT_CHOICE" in
    claude)
        echo -e "${GREEN}${BOLD}✓ Ready for Claude Code!${NC}"
        echo -e "  • Instructions file: ${BOLD}CLAUDE.md${NC} (and custom slash commands in ${BOLD}.claude/commands/${NC})"
        echo -e "  • Slash commands: ${CYAN}/project:verify${NC}, ${CYAN}/project:benchmark${NC}, ${CYAN}/project:zenhub-task${NC}"
        echo -e "  • Make sure ${BOLD}ANTHROPIC_API_KEY${NC} is set in ${BOLD}.env${NC} if running live Claude 3.5/3.7 Sonnet benchmarks."
        ;;
    gemini)
        echo -e "${GREEN}${BOLD}✓ Ready for Google Gemini & Antigravity!${NC}"
        echo -e "  • Instructions file: ${BOLD}GEMINI.md${NC}"
        echo -e "  • Make sure ${BOLD}GEMINI_API_KEY${NC} is set in ${BOLD}.env${NC} if running live Gemini 3.8 Flash benchmarks."
        ;;
    codex|cursor|copilot)
        echo -e "${GREEN}${BOLD}✓ Ready for ${AGENT_CHOICE}!${NC}"
        echo -e "  • Instructions file: ${BOLD}AGENTS.md${NC}"
        echo -e "  • Codex sandbox profiles: ${BOLD}.codex/config.toml${NC}"
        echo -e "  • Make sure ${BOLD}OPENAI_API_KEY${NC} is set in ${BOLD}.env${NC} if running live gpt-6-luna / GPT-4o benchmarks."
        ;;
    *)
        echo -e "${GREEN}${BOLD}✓ Standard setup complete!${NC}"
        echo -e "  • Unified agent guidelines available in ${BOLD}AGENTS.md${NC}, ${BOLD}CLAUDE.md${NC}, and ${BOLD}GEMINI.md${NC}."
        ;;
esac

# 6. Verification Summary
echo -e "\n${BLUE}${BOLD}======================================================================${NC}"
echo -e "${GREEN}${BOLD}   Setup Successful! Next Steps:                                      ${NC}"
echo -e "${BLUE}${BOLD}======================================================================${NC}"
echo -e "1. Activate your virtual environment in any new terminal:"
echo -e "     ${BOLD}source .venv/bin/activate${NC}"
echo -e "2. Verify code quality and scaffolding checks:"
echo -e "     ${BOLD}make lint${NC}"
echo -e "3. Open the primary Jupyter Notebook:"
echo -e "     ${BOLD}jupyter lab CS440_Group2_Final_Project.ipynb${NC} (or open in VS Code)"
echo -e "4. Check your assigned ZenHub / GitHub issue:"
echo -e "     ${BOLD}git checkout feat/issue-<number>-<description>${NC}"
echo -e "5. Reminder: ${YELLOW}All Markdown sections marked '✍️ [HUMAN-AUTHORED REPORT SECTION — NO AI]' must be written 100% by hand!${NC}"
echo -e "${BLUE}======================================================================${NC}\n"
