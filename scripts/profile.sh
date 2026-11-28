#!/usr/bin/env bash
# Profile the GPU variants with Nsight Systems (timeline) and Nsight Compute (per-kernel metrics).
#   bash scripts/profile.sh [SIZE] [K] [INPUT.ppm]   default: 4096 8, synthetic image of SIZE^2
# Output: results/profiling/
set -euo pipefail

SIZE=${1:-4096}
K=${2:-8}
INPUT=${3:-}
if [ -n "$INPUT" ]; then SRC=(--input "$INPUT"); else SRC=(--synthetic "$SIZE"); fi
BIN=build/kmeans_quant
OUT=results/profiling
mkdir -p "$OUT"
log() { echo "[$(date +%H:%M:%S)] [profile] $*"; }

[ -x "$BIN" ] || { log "binary $BIN missing - run make first"; exit 1; }

if command -v nsys >/dev/null; then
  log "step 1: Nsight Systems timeline of all GPU variants (${SIZE}^2, K=$K, 20 iters, 1 run each)"
  nsys profile --force-overwrite true -o "$OUT/nsys_${SIZE}_k${K}" --stats=true \
    "$BIN" "${SRC[@]}" --k "$K" --iters 20 --impl gpu --runs 1 --warmup 0 --no-verify --log-level 1 \
    > "$OUT/nsys_${SIZE}_k${K}_stats.txt" 2>&1 || log "nsys failed (see $OUT/nsys_${SIZE}_k${K}_stats.txt)"
  log "        wrote $OUT/nsys_${SIZE}_k${K}.nsys-rep and _stats.txt"
else
  log "step 1: nsys not found, skipping"
fi

if command -v ncu >/dev/null; then
  # RED/ATOM sectors at L2 show global atomic traffic; shared atomics show up in the l1tex counters.
  METRICS=gpu__time_duration.sum,dram__bytes_read.sum,lts__t_sectors_op_red.sum,lts__t_sectors_op_atom.sum,l1tex__data_pipe_lsu_wavefronts_mem_shared_op_atom.sum,smsp__sass_inst_executed_op_global_red.sum
  for V in naive const shared soa; do
    log "step 2: Nsight Compute on variant '$V' (one assignment kernel launch)"
    NCU_ARGS=(--force-overwrite -o "$OUT/ncu_${V}_${SIZE}_k${K}" --kernel-name regex:assign --launch-count 1
              --section SpeedOfLight --section MemoryWorkloadAnalysis --section Occupancy --section LaunchStats)
    APP=("$BIN" "${SRC[@]}" --k "$K" --iters 1 --impl "$V" --runs 1 --warmup 0 --no-verify --log-level 0)
    if ! ncu "${NCU_ARGS[@]}" --metrics "$METRICS" "${APP[@]}" > /dev/null 2>"$OUT/ncu_${V}_err.txt"; then
      log "        retrying without extra atomic metrics (some names differ between GPU generations)"
      ncu "${NCU_ARGS[@]}" "${APP[@]}" > /dev/null 2>"$OUT/ncu_${V}_err.txt" \
        || { log "ncu failed for $V (needs GPU counter permission; see $OUT/ncu_${V}_err.txt)"; continue; }
    fi
    ncu --import "$OUT/ncu_${V}_${SIZE}_k${K}.ncu-rep" --page details > "$OUT/ncu_${V}_${SIZE}_k${K}.txt"
    log "        wrote $OUT/ncu_${V}_${SIZE}_k${K}.ncu-rep and .txt"
  done
else
  log "step 2: ncu not found, skipping"
fi
log "done"
