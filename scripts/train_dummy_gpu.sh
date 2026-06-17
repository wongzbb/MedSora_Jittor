#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
python train.py --epochs 1 --steps-per-epoch 5 --batch-size 1
