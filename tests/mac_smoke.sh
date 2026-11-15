#!/usr/bin/env bash
# Tiny end-to-end run of every step on the dev Mac (tag _mac). Exercises code paths only; NOT results.
set -euo pipefail
cd "$(dirname "$0")/.."
# keep macOS awake for the whole chain (re-exec under caffeinate once)
if [[ "$(uname)" == "Darwin" && -z "${CAFFEINATED:-}" ]]; then CAFFEINATED=1 exec caffeinate -i "$0" "$@"; fi
export MUJOCO_GL=${MUJOCO_GL:-cgl}
PY=${PY:-python}
C="--config tests/mac_config.yaml --tag _mac"
step() { echo; echo "=================== $* ($(date +%T))"; }
step 2 h_sweep;          $PY scripts/h_sweep.py $C --tasks 0,5 --states-per-task 1
step 3 baseline;         $PY scripts/baseline.py $C --tasks 0,5 --states-per-task 2
step 4 verify_sampling;  $PY scripts/verify_sampling.py $C --tasks 0,5 --states-per-task 1 --k-episodes 8 --n-timing 3
step 5 headroom;         $PY scripts/headroom.py $C --tasks 5 --states-per-task 1 --attempts 2
step 6 robometer_check;  $PY scripts/robometer_check.py $C --n 4
step 7 gen_train_states; $PY scripts/gen_train_states.py $C --tasks 0,5 --per-task 3
step 8 collect;          $PY scripts/collect_rollouts.py $C --tasks 0,5 --per-task 1
step 9 label;            $PY scripts/label_robometer.py $C
step 10 targets;         $PY scripts/derive_targets.py $C
step 11 splits;          $PY scripts/make_splits.py $C
step 12 random;          $PY scripts/selection_eval.py $C --scorer random --K 8 --tasks 0,5 --states-per-task 1
step 12 medoid;          $PY scripts/selection_eval.py $C --scorer medoid --K 8 --tasks 0,5 --states-per-task 1
step 12 compare;         $PY scripts/compare_runs.py --config tests/mac_config.yaml baseline_h10_mac sel_medoid_K8_s0_h10_mac
step 13 cost;            $PY scripts/cost_projection.py $C
step done
