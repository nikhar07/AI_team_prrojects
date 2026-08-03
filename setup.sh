#!/usr/bin/env bash
# One-time setup: make sure Ollama is running and the model is downloaded.
# Usage:  bash setup.sh [model]      (default: qwen2.5:1.5b — fast)
set -euo pipefail

MODEL="${1:-qwen2.5:1.5b}"

echo "==> Checking Ollama..."
if ! command -v ollama >/dev/null 2>&1; then
  echo "Ollama is not installed. Install it first:"
  echo "    brew install ollama"
  exit 1
fi

# Start ollama if it isn't running.
if ! curl -s http://localhost:11434/api/tags >/dev/null 2>&1; then
  echo "==> Starting Ollama in the background..."
  nohup ollama serve >/tmp/ollama.log 2>&1 &
  sleep 3
fi

echo "==> Pulling model: $MODEL"
ollama pull "$MODEL"

echo
echo "Model '$MODEL' is ready."
echo "Run the team with:"
echo "    python run_team.py --dir ./output --model $MODEL \"your task here\""
