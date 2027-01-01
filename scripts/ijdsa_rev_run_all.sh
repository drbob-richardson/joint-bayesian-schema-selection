#!/bin/bash
# Regenerates every dump in this directory. ~20 min total on a laptop.
# Run from the repository root:  bash paper/2-subgraph-ijdsa/reviews/runs/run_all.sh
set -u
cd "$(dirname "$0")/../../../.."
export PYTHONPATH="$PWD/scripts"
PY=.venv/bin/python
LOG=paper/2-subgraph-ijdsa/reviews/runs/run_all.log
: > "$LOG"
for ds in bird spider; do
  for mode in xfit lodo sweep recal unary ddl; do
    echo "### $mode $ds (MIN_GOLD=2)" | tee -a "$LOG"
    $PY scripts/ijdsa_rev_runs.py "$mode" "$ds" >> "$LOG" 2>&1 || echo "FAILED $mode $ds" | tee -a "$LOG"
  done
  for mode in xfit lodo; do
    echo "### $mode $ds (MIN_GOLD=1, single-table included, M7)" | tee -a "$LOG"
    MIN_GOLD=1 $PY scripts/ijdsa_rev_runs.py "$mode" "$ds" >> "$LOG" 2>&1 || echo "FAILED $mode $ds sg1" | tee -a "$LOG"
  done
done
echo "### drift guard" | tee -a "$LOG"
for ds in bird spider; do $PY scripts/ijdsa_rev_model.py "$ds" >> "$LOG" 2>&1; done
echo "ALL DONE" | tee -a "$LOG"

# feature variants under leave-one-database-out (added after the first pass)
for ds in bird spider; do
  for mode in unary ddl; do
    echo "### $mode $ds (PROTO=lodo)" | tee -a "$LOG"
    PROTO=lodo $PY scripts/ijdsa_rev_runs.py "$mode" "$ds" >> "$LOG" 2>&1 \
      || echo "FAILED $mode $ds lodo" | tee -a "$LOG"
  done
done
echo "ALL DONE (incl. lodo variants)" | tee -a "$LOG"
