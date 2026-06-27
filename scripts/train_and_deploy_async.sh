#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
LOG="$ROOT/training.log"
STATUS="$ROOT/training.status"

cd "$ROOT"
echo "running" > "$STATUS"

{
  echo "[$(date)] Starting dataset generation..."
  python3 src/data_generator.py

  echo "[$(date)] Starting training..."
  python3 src/main.py

  if [ -f src/evaluate.py ]; then
    echo "[$(date)] Running evaluation..."
    python3 src/evaluate.py
  fi

  echo "[$(date)] Deploying to WhiteBoard..."
  bash scripts/deploy_to_whiteboard.sh

  echo "[$(date)] Done."
  echo "success" > "$STATUS"
} >> "$LOG" 2>&1 || {
  echo "failed — see $LOG" > "$STATUS"
  exit 1
}
