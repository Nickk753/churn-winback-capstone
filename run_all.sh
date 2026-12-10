#!/usr/bin/env bash
# Reproduce everything from a fresh clone (after placing the data, see README).
set -euo pipefail
python scripts/get_data.py || echo "Download failed: place data/raw/online_retail_II.xlsx manually (see README)."
python -m src.run_experiments
python -m src.score --cutoff 2011-09-01 --capacity 0.20
