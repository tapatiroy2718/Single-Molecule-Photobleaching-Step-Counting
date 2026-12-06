#!/usr/bin/env bash
# Reproduce every result and figure (about 1 minute).
set -euo pipefail
cd "$(dirname "$0")"
python src/experiments.py
