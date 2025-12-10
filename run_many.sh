#!/usr/bin/env bash
set -euo pipefail

# ---- config ----
CCX="ccx_2.21_MT"          # CalculiX binary
MAX_PAR=3                  # max concurrent runs
THREADS=8                  # threads per run (3*8 = 24)
GLOB="${1:-*.inp}"         # pattern or list file via xargs
LOGDIR="${LOGDIR:-logs}"   # logs/ by default
FORCE="${FORCE:-0}"        # FORCE=1 to re-run even if results exist
EXTRA_OPTS="${EXTRA_OPTS:-}"# extra ccx flags, e.g. "-ccxopts ..."
# Optional OpenMP pinning (good on NUMA/HT systems)
export OMP_NUM_THREADS="$THREADS"
export OMP_PROC_BIND=close
export OMP_PLACES=cores
# ----------------

mkdir -p "$LOGDIR"

run_case () {
  local inp="$1"
  [[ -f "$inp" ]] || { echo "skip: $inp not found"; return 0; }
  local dir base
  dir="$(dirname "$inp")"
  base="$(basename "$inp" .inp)"

  # skip if a previous result exists (edit to your taste)
  if [[ "$FORCE" != "1" && -s "$dir/$base.frd" ]]; then
    echo "skip: $inp (found $base.frd)"
    return 0
  fi

  echo "start: $inp"
  # run in the input's directory so *INCLUDE relative paths work
  (
    cd "$dir"
    /usr/bin/time -f "TIME %E  MEM %M KB" \
      "$CCX" -i "$base" $EXTRA_OPTS \
      > "../$LOGDIR/${base}.log" 2>&1
  )
  local rc=$?
  if [[ $rc -eq 0 ]]; then
    echo "done:  $inp"
  else
    echo "fail:  $inp (rc=$rc). See $LOGDIR/${base}.log"
  fi
  return $rc
}

# kill children on Ctrl-C or SIGTERM
trap 'echo "stopping…"; pkill -P $$ || true; wait || true; exit 130' INT TERM

# queue with concurrency control (bash 5: wait -n)
active=0
rc_any=0

# Expand pattern or read a list from stdin:
#   ./run_many.sh                # runs *.inp in cwd
#   ./run_many.sh "cases/*.inp"  # runs matching
#   find cases -name "*.inp" | xargs -r -n1 ./run_many.sh --
inputs=()
if [[ "${1:-}" == "--" ]]; then
  # called by xargs path-by-path
  shift
  inputs=("$@")
else
  # simple glob
  shopt -s nullglob
  inputs=( $GLOB )
  shopt -u nullglob
fi

if [[ ${#inputs[@]} -eq 0 ]]; then
  echo "no .inp found for pattern: $GLOB"
  exit 0
fi

for inp in "${inputs[@]}"; do
  run_case "$inp" &
  ((active++))
  if (( active >= MAX_PAR )); then
    if ! wait -n; then rc_any=1; fi
    ((active--))
  fi
done

# wait remaining
while (( active > 0 )); do
  if ! wait -n; then rc_any=1; fi
  ((active--))
done

exit "$rc_any"
