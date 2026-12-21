#!/usr/bin/env bash
# Runs the GPU jobs in order, resumable, then packages the compact results.
#   bash run_all_gpu.sh            # the Round 4 (TACL) jobs 05 06 07 08
#   bash run_all_gpu.sh 05 07      # only these jobs (still packages at the end)
#   bash run_all_gpu.sh 09         # OPTIONAL: R1-Searcher's own stack (several GPU-hours, ~250 GB disk)
#   bash run_all_gpu.sh 01 02 03 04   # the Round 3 jobs (already run; results are in the repository)
# A finished job leaves outputs/.done_<job>; delete it to force a re-run. Logs: logs/<job>.log
set -uo pipefail
cd "$(dirname "$0")"
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
export VLLM_ENABLE_V1_MULTIPROCESSING=${VLLM_ENABLE_V1_MULTIPROCESSING:-0}
OUTDIR=$(python -c "import common; print(common.OUT)")
mkdir -p logs "$OUTDIR"
JOBS=("$@"); [ ${#JOBS[@]} -eq 0 ] && JOBS=(05 06 07 08)
declare -A SCRIPT=([01]=01_qpp_retrieval_scores.py [02]=02_disjoint_self_consistency.py \
                   [03]=03_native_retriever_and_direct_prompt.py [04]=04_latency_benchmark.py \
                   [05]=05_rag_draws.py [06]=06_judge_subsample.py [07]=07_agents_budget0.py \
                   [08]=08_flare_dragin_sweep.py [09]=09_build_r1searcher_native_index.py)
python -u preflight.py "${JOBS[@]}" || { echo "!! preflight failed: fix the items marked FAIL (see RUNPOD_README.md)"; exit 1; }
FAILED=0
for j in "${JOBS[@]}"; do
  if [ -f "$OUTDIR/.done_$j" ]; then echo "[skip] job $j already finished"; continue; fi
  echo "== job $j: ${SCRIPT[$j]}  ($(date -u +%FT%TZ))" | tee -a "logs/$j.log"
  python -u "${SCRIPT[$j]}" 2>&1 | tee -a "logs/$j.log"
  rc=${PIPESTATUS[0]}
  if [ "$rc" -eq 0 ]; then touch "$OUTDIR/.done_$j"; else echo "!! job $j failed (exit $rc); re-run to resume" | tee -a "logs/$j.log"; FAILED=1; fi
done
bash package_outputs.sh
exit $FAILED
