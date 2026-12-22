#!/bin/bash
# Recompute every reported number, table, and figure from the stored runs (no GPU needed):  bash reproduce.sh
# Figures additionally need the aligned rasters written by code/prep.py into data/.
set -euo pipefail; cd "$(dirname "$0")"; export PYTHONDONTWRITEBYTECODE=1; PY="${PY:-python3}"; mkdir -p out/generated out/figures
"$PY" code/analyze.py --data data --runs results/runs --out results/analysis
"$PY" code/make_paper.py --data data --analysis results/analysis --out out/generated
"$PY" code/compare_v2.py --data data --runs results/runs_v2 --out results/analysis > results/analysis/v2_report.txt
"$PY" code/make_paper_v2.py --v2 results/analysis/v2_numbers.json --pca results/analysis/baselines.json --main results/analysis/numbers.json --out out/generated
"$PY" code/compare_v3.py --data data --runs results/runs_v3 --out results/analysis > results/analysis/v3_report.txt
"$PY" code/make_paper_v3.py --v3 results/analysis/v3_numbers.json --pca results/analysis/baselines.json --main results/analysis/numbers.json --out out/generated
if ls data/aligned_*.tif >/dev/null 2>&1; then "$PY" code/figs.py --data data --analysis results/analysis --runs results/runs --out out/figures; else echo "figures skipped: run code/prep.py first"; fi
echo "done: tables and sentences in out/generated"
