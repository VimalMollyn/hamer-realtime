#!/usr/bin/env bash
# One-shot setup for realtime HaMeR on Apple Silicon (macOS) using uv.
#
# Usage:   bash setup_mac_uv.sh
# Requires: uv (https://docs.astral.sh/uv/), and the MANO model (see step 4).
set -euo pipefail

VENV="${VIRTUAL_ENV:-.venv}"

echo "==> 1/5  Creating Python 3.10 venv at $VENV"
uv venv --python 3.10 "$VENV"
export VIRTUAL_ENV="$VENV"

echo "==> 2/5  Installing dependencies (torch+MPS, mediapipe, smplx, pyrender, ...)"
uv pip install pip setuptools wheel
uv pip install -r requirements-mac.txt
# chumpy's build imports pip, so install it without build isolation:
uv pip install chumpy --no-build-isolation
# Install the hamer package itself without its (heavy) declared deps:
uv pip install -e . --no-deps

echo "==> 3/5  Downloading HaMeR demo data (~5.8 GB: checkpoint + configs)"
if [ ! -f _DATA/hamer_ckpts/checkpoints/hamer.ckpt ]; then
  curl -L -C - -o hamer_demo_data.tar.gz \
    "https://www.cs.utexas.edu/~pavlakos/hamer/data/hamer_demo_data.tar.gz"
  tar -xf hamer_demo_data.tar.gz
fi

echo "==> 4/5  MANO model"
if [ ! -f _DATA/data/mano/MANO_RIGHT.pkl ]; then
  echo "  !! MANO_RIGHT.pkl is license-gated and NOT bundled."
  echo "  !! Register at https://mano.is.tue.mpg.de, download MANO v1.2, then:"
  echo "        cp <path>/mano_v1_2/models/MANO_RIGHT.pkl _DATA/data/mano/"
else
  echo "  MANO_RIGHT.pkl already present."
fi

echo "==> 5/5  Done. Run the realtime demo with:"
echo "        python realtime_demo.py --camera-id 1"
