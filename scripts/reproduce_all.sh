#!/usr/bin/env bash
# 一键从 results/final/banks_config.json 指定的交付库生成论文全部表格 CSV 到 results/final/tables/
# 用法:
#   bash scripts/reproduce_all.sh
#   bash scripts/reproduce_all.sh --banks-config results/final/banks_config.json --out-dir results/final/tables
#   bash scripts/reproduce_all.sh --smoke
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT:?}"

PY="${REPO_ROOT}/.venv-cpu/bin/python"
if [[ ! -x "${PY}" ]]; then
  echo "[ERROR] Expected Python venv at ${PY}" >&2
  exit 1
fi

BANKS_CONFIG="results/final/banks_config.json"
FROZEN_CONFIG="results/final/frozen_config.json"
OUT_DIR="results/final/tables"
SMOKE_FLAG=""
EXTRA_BOOT_ARGS=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --banks-config)
      BANKS_CONFIG="${2:?--banks-config requires a path}"
      shift 2
      ;;
    --frozen-config)
      FROZEN_CONFIG="${2:?--frozen-config requires a path}"
      shift 2
      ;;
    --out-dir)
      OUT_DIR="${2:?--out-dir requires a path}"
      shift 2
      ;;
    --n-boot)
      EXTRA_BOOT_ARGS+=(--n-boot "${2:?--n-boot requires an integer}")
      shift 2
      ;;
    --smoke)
      SMOKE_FLAG="--smoke"
      shift
      ;;
    -h|--help)
      sed -n '2,6p' "$0"
      exit 0
      ;;
    *)
      echo "[ERROR] Unknown argument: $1" >&2
      exit 1
      ;;
  esac
done

: "${BANKS_CONFIG:?}" "${FROZEN_CONFIG:?}" "${OUT_DIR:?}"

T_START=$(date +%s)
ACTIVE_DESC="$("${PY}" - "${BANKS_CONFIG}" <<'PYEOF'
import json, sys
cfg = json.load(open(sys.argv[1], encoding="utf-8"))
ap = cfg["active_pair"]
print(f"center={ap['center']}, four_window={ap['four_window']}, thresholds={cfg['thresholds']['path']}")
PYEOF
)"

echo "================================================================"
echo "[reproduce_all] Start: $(date -Iseconds)"
echo "[reproduce_all] Config: ${BANKS_CONFIG} (${ACTIVE_DESC})"
echo "[reproduce_all] Output: ${OUT_DIR}/"
[[ -n "${SMOKE_FLAG}" ]] && echo "[reproduce_all] Mode: SMOKE TEST"
echo "================================================================"

echo "[Step 1/5] Verifying frozen_config & banks_config asset SHA-256..."
"${PY}" scripts/repro_eval_configured.py \
  --banks-config "${BANKS_CONFIG}" \
  --frozen-config "${FROZEN_CONFIG}" \
  --split verify_only

echo "[Step 2/5] Evaluating dev_182 (center + four_window, report & decision split)..."
"${PY}" scripts/repro_eval_configured.py \
  --banks-config "${BANKS_CONFIG}" \
  --frozen-config "${FROZEN_CONFIG}" \
  --split dev_182 \
  --out-dir "${OUT_DIR}" \
  ${SMOKE_FLAG} \
  "${EXTRA_BOOT_ARGS[@]}"

echo "[Step 3/5] Logging holdout_421 access BEFORE reading holdout labels..."
PURPOSE="reproduce_all.sh (${ACTIVE_DESC}): 一键复现生成论文保留集表格(表5.6/表5.7/图5.15/配对Bootstrap), report-only"
if [[ -n "${SMOKE_FLAG}" ]]; then
  PURPOSE="[smoke] ${PURPOSE}"
fi
"${PY}" scripts/log_holdout_access.py \
  --script "scripts/reproduce_all.sh" \
  --purpose "${PURPOSE}"

echo "[Step 4/5] Evaluating holdout_421 (center + four_window, strictly report-only)..."
"${PY}" scripts/repro_eval_configured.py \
  --banks-config "${BANKS_CONFIG}" \
  --frozen-config "${FROZEN_CONFIG}" \
  --split holdout_421 \
  --out-dir "${OUT_DIR}" \
  ${SMOKE_FLAG} \
  "${EXTRA_BOOT_ARGS[@]}"

echo "[Step 5/5] Exporting all thesis CSV tables to ${OUT_DIR}/..."
"${PY}" scripts/export_thesis_tables.py \
  --banks-config "${BANKS_CONFIG}" \
  --out-dir "${OUT_DIR}"

T_END=$(date +%s)
ELAPSED=$((T_END - T_START))
echo "================================================================"
echo "[reproduce_all] DONE in ${ELAPSED}s ($(date -Iseconds))"
ls -lh "${OUT_DIR}"/*.csv "${OUT_DIR}/repro_run_summary.json"
echo "================================================================"
