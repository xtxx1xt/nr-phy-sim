#!/usr/bin/env bash
# One-time setup on macOS (Intel or Apple silicon). Safe to run again.
#
#   cd ~/Desktop/5G/nr-phy-sim && bash setup_mac.sh
#
# 1. creates the conda env "nrsim" (Python 3.11, from conda-forge) if it does not exist
# 2. installs the pinned packages with pip (same versions as CI) and this project in editable mode,
#    which also compiles the C++ decoder core (needs Apple's command line tools: xcode-select --install)
# 3. registers the Jupyter kernel "Python (nrsim)"
# 4. runs the fast test suite and the full AWGN validation
# 5. makes the first git commit (if this folder is not a git repo yet)
set -euo pipefail
cd "$(dirname "$0")"
ENV_NAME=nrsim

step() { printf '\n\033[1m==> %s\033[0m\n' "$1"; }

step "Locating conda"
if ! command -v conda >/dev/null 2>&1; then
  for base in "$HOME/anaconda3" "$HOME/miniconda3" "$HOME/miniforge3" /opt/anaconda3 /opt/miniconda3 /usr/local/anaconda3; do
    if [ -f "$base/etc/profile.d/conda.sh" ]; then
      # shellcheck disable=SC1091
      source "$base/etc/profile.d/conda.sh"
      break
    fi
  done
fi
command -v conda >/dev/null 2>&1 || { echo "conda not found. Install Anaconda or Miniforge first."; exit 1; }
# shellcheck disable=SC1091
set +u; source "$(conda info --base)/etc/profile.d/conda.sh"; set -u
echo "conda: $(conda --version) at $(conda info --base)"

step "Creating env '$ENV_NAME' (Python 3.11)"
if conda env list | awk '{print $1}' | grep -qx "$ENV_NAME"; then
  echo "env '$ENV_NAME' already exists, reusing it"
else
  # conda-forge only: avoids the Anaconda default-channel terms prompt
  conda create -y -n "$ENV_NAME" -c conda-forge --override-channels python=3.11
fi
# conda's activate/deactivate hooks (e.g. proj4 in base) reference unset variables,
# so relax "set -u" just for activation.
set +u
conda activate "$ENV_NAME"
set -u
echo "python: $(python --version) at $(command -v python)"

step "Installing pinned packages and the project"
python -m pip install --upgrade pip
pip install -r requirements-dev.txt
pip install -e . --no-deps

step "Registering Jupyter kernel 'Python (nrsim)'"
python -m ipykernel install --user --name "$ENV_NAME" --display-name "Python (nrsim)"

step "Fast tests"
pytest -m "not slow"

step "Full AWGN validation (all cores)"
nrsim run configs/awgn_ber.yaml -j 0 --check

step "Git"
if [ -d .git ]; then
  echo "already a git repo, skipping"
elif [ -z "$(git config user.email || true)" ]; then
  echo "git has no user.name / user.email yet. Set them, then rerun this script:"
  echo '  git config --global user.name  "Your Name"'
  echo '  git config --global user.email "you@example.com"'
else
  git init -q -b main
  git add .
  git commit -q -m "Day 1-2: 38.211 QAM mapper/demapper, Monte Carlo engine, AWGN validation"
  git log --oneline -1
fi

step "Done"
echo "Figure: results/awgn_ber/ber_awgn.png   (open it with: open results/awgn_ber/ber_awgn.png)"
echo "Notebook: start Jupyter, open notebooks/01_quickstart.ipynb, choose kernel 'Python (nrsim)'"
echo "Every new terminal: conda activate $ENV_NAME"
