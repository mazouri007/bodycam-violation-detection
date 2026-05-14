#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DEFAULT_PYTHON="/root/autodl-tmp/violent/.conda310/bin/python"
PYTHON_BIN="${PYTHON_BIN:-$DEFAULT_PYTHON}"

if [[ $# -lt 2 ]]; then
  echo "Usage: PYTHON_BIN=/path/to/python ./START.sh <static|coarse|fine|all> <source> [extra args...]"
  exit 1
fi

MODE="$1"
SOURCE="$2"
shift 2

cd "$SCRIPT_DIR"
"$PYTHON_BIN" run_demo.py --only "$MODE" --source "$SOURCE" "$@"
