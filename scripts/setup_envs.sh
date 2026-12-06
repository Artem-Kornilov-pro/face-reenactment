#!/usr/bin/env bash
# Creates one isolated Python 3.10 environment per tool (uv) from the frozen lists in envs/.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
for e in tpsmm sadtalker altfreezing genconvit; do
  uv venv -q -p 3.10 "$ROOT/.venvs/$e"
  uv pip install -q -p "$ROOT/.venvs/$e/bin/python" -r "$ROOT/envs/$e.txt"
  echo "env $e ready"
done
