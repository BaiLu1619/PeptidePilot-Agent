#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
if [ -n "${PYTHON:-}" ]; then
  PY="$PYTHON"
elif [ -x "$ROOT/.venv/bin/python" ]; then
  PY="$ROOT/.venv/bin/python"
else
  PY="python"
fi
export PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
"$PY" -m uvicorn --app-dir "$ROOT/services/amp_diffusion" app:app --host 127.0.0.1 --port 8010 &
"$PY" -m uvicorn --app-dir "$ROOT/services/esm2" app:app --host 127.0.0.1 --port 8011 &
AMP_DIFFUSION_URL=http://127.0.0.1:8010 ESM2_URL=http://127.0.0.1:8011 \
  "$PY" -m peptidepilot.cli serve --host 127.0.0.1 --port 8000
