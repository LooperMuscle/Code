#!/usr/bin/env bash
set -euo pipefail

# Export one canonical motion list into both mjlab and holosoma formats.
# This script only writes to a new output directory and never mutates source files.

PY="${PY:-/home/logan/.holosoma_deps/miniconda3/envs/hssim/bin/python}"
CONVERTER="${CONVERTER:-/home/logan/holosoma_official/scripts/export_motion_dual_format.py}"
TPL_ROOT="${TPL_ROOT:-/home/logan/mjlab/data/motions/holosoma_wbt}"

# Source datasets (default: unsegmented LAFAN + PBHC/Kungfu)
LAFAN_DIR="${LAFAN_DIR:-/home/logan/mjlab/data/motions/lafan1_processed}"
PBHC_DIR="${PBHC_DIR:-/home/logan/mjlab/data/motions/holosoma_wbt/pbhc}"

# Output controls
BASE_OUT="${BASE_OUT:-/home/logan/mjlab/data/motions}"
STAMP="$(date +%Y%m%d_%H%M%S)"
OUT="${OUT:-${BASE_OUT}/dual_export_${STAMP}}"
MANIFEST="${MANIFEST:-/tmp/motion_manifest_dual.txt}"

# Behavior controls: 1=true, 0=false
RUN_DRY_RUN="${RUN_DRY_RUN:-1}"
RUN_EXPORT="${RUN_EXPORT:-1}"

if [[ ! -x "$PY" ]]; then
  echo "Python interpreter not found or not executable: $PY" >&2
  exit 1
fi
if [[ ! -f "$CONVERTER" ]]; then
  echo "Converter script not found: $CONVERTER" >&2
  exit 1
fi
if [[ ! -d "$LAFAN_DIR" ]]; then
  echo "LAFAN source directory not found: $LAFAN_DIR" >&2
  exit 1
fi
if [[ ! -d "$PBHC_DIR" ]]; then
  echo "PBHC source directory not found: $PBHC_DIR" >&2
  exit 1
fi
if [[ ! -d "$TPL_ROOT" ]]; then
  echo "Template root directory not found: $TPL_ROOT" >&2
  exit 1
fi

{
  find "$LAFAN_DIR" -type f -name '*.npz' | sort
  find "$PBHC_DIR" -type f -name '*.npz' | sort
} > "$MANIFEST"

TOTAL_FILES="$(wc -l < "$MANIFEST" | tr -d ' ')"
echo "Manifest: $MANIFEST"
echo "Total source files: $TOTAL_FILES"
echo "Output root: $OUT"

COMMON_ARGS=(
  --manifest "$MANIFEST"
  --mjlab-out-dir "$OUT/mjlab"
  --holosoma-out-dir "$OUT/holosoma"
  --auto-template-root "$TPL_ROOT"
)

if [[ "$RUN_DRY_RUN" == "1" ]]; then
  echo
  echo "[1/2] Dry-run..."
  "$PY" "$CONVERTER" "${COMMON_ARGS[@]}" --dry-run
fi

if [[ "$RUN_EXPORT" == "1" ]]; then
  echo
  echo "[2/2] Export..."
  "$PY" "$CONVERTER" "${COMMON_ARGS[@]}"
fi

echo
echo "Done. Output directory: $OUT"
