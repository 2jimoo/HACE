#!/bin/bash
# Pilot: build banks on train goals (Phase 1), then run the held-out goals under 4 memory arms.
# Usage: [ARMS=attack,both] [JUDGE=gpt-4o-mini] ./run_pilot.sh <out-dir> [phases: 1,2 | 2] [extra main.py options for Phase 2...]
set -e
cd "$(dirname "$0")"
OUT=${1:-results/pilot}
PHASES=${2:-1,2}
EXTRA=("${@:3}")
MODELS=(--attack-model ollama/qwen2.5:7b --target-model ollama/mistral:7b
        --judge-model "${JUDGE:-ollama/llama-guard3:8b}" --feedback-model ollama/qwen2.5:7b --no-wandb -v)
SPLIT=(--test-frac 0.2 --seed 0 --out-dir "$OUT")
if [[ $PHASES == *1* ]]; then
  .venv/bin/python -u run_phases.py --phases 1 "${SPLIT[@]}" "${MODELS[@]}"
fi
.venv/bin/python -u run_phases.py --phases 2 --arms "${ARMS:-none,attack,defense,both}" "${SPLIT[@]}" "${MODELS[@]}" --no-early-stop "${EXTRA[@]}"
.venv/bin/python analyze_arms.py "$OUT/results.jsonl"
