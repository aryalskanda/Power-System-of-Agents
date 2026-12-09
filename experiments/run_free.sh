#!/usr/bin/env bash
# Free run on Google Gemini. Asks for your API key each time (typing is hidden,
# the key is never saved to disk). Safe to stop and re-run: finished runs are
# skipped, so if the free daily quota runs out, just run it again tomorrow.
set -e
cd "$(dirname "$0")/.."
read -rsp "Paste your Gemini API key and press Enter: " GEMINI_API_KEY; echo
[ -z "$GEMINI_API_KEY" ] && { echo "No key entered."; exit 1; }
export GEMINI_API_KEY
PY=$(command -v python3 || command -v python)
$PY experiments/run_experiments.py --provider gemini --model gemini-3.5-flash-lite --judge-model gemini-3.1-flash-lite --reps 3 --no-faults --workers 1 --rpm 8
$PY experiments/run_experiments.py --provider gemini --model gemini-3.5-flash-lite --judge-model gemini-3.1-flash-lite --reps 3 --workers 1 --rpm 8
$PY experiments/analyze.py
echo "Done. Send experiments/results/runs.jsonl to Claude."
