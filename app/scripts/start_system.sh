#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
LOCAL_CPU="/home/k/projects/exeriment/exeriment0/takeover_20261107_2230/cpu_env/bin/python"
[[ -x "$LOCAL_CPU" ]] || LOCAL_CPU=python3
PYTHON="${PATCHCORE_PYTHON:-$LOCAL_CPU}"
FAISS_SITE="${PATCHCORE_FAISS_SITE-$ROOT/artifacts/autonomous-phase2/cpu-env/lib/python3.12/site-packages}"
WEB_SITE="${PATCHCORE_WEB_SITE-$ROOT/.system-deps}"
cd "$ROOT"
command -v "$PYTHON" >/dev/null || { printf '找不到 Python：%s\n' "$PYTHON" >&2; exit 1; }
for site in "$FAISS_SITE" "$WEB_SITE"; do
  if [[ -n "$site" && -d "$site" ]]; then
    export PYTHONPATH="$site${PYTHONPATH:+:$PYTHONPATH}"
  fi
done
export PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1
exec "$PYTHON" -m uvicorn system.app:app --host 127.0.0.1 --port "${PATCHCORE_PORT:-8000}"
