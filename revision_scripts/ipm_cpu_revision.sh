#!/usr/bin/env bash
# IP&M CPU revision analyses (Major Comments M1-M8, M12), from the released per-question runs only.
# Run from the repository root after ./reproduce.sh (it writes revision_outputs/frames and s2_learned_gate_oof.pkl).
#   bash revision_scripts/ipm_cpu_revision.sh [MANUSCRIPT.docx] [PIPELINE_BOOTSTRAP_B=1000]
# The reference audit needs network access to api.crossref.org, arxiv.org and export.arxiv.org.
set -euo pipefail
cd "$(dirname "$0")/.."
DOCX=${1:-manuscript/SEARCHCAL_manuscript_IPM_v4.docx}
BP=${2:-1000}
RS=revision_scripts; OUT=revision_outputs; WORK=${WORK:-.repro_work}
export PYTHONPATH="$PWD/src:${PYTHONPATH:-}"
[ -f $OUT/s2_learned_gate_oof.pkl ] || { echo "run ./reproduce.sh first (needs $OUT/s2_learned_gate_oof.pkl)"; exit 1; }
[ -d "$WORK/runs" ] || tar -xJf $OUT/raw_runs/raw_e1_e3_e4_runs.tar.xz -C "$WORK"
[ -d "$WORK/gpu/raw_g6_heldout/heldout" ] || { mkdir -p "$WORK/gpu/raw_g6_heldout"; tar -xzf $OUT/gpu_v5/raw/raw_g6_heldout.tgz -C "$WORK/gpu/raw_g6_heldout"; }
RUNS=$WORK/runs; HELD=$WORK/gpu/raw_g6_heldout/heldout
python $RS/ipm_m1_strict_metrics.py $RUNS $HELD $OUT          # M1  (~3 min)
python $RS/ipm_m2_m3_agents.py $RUNS $OUT                     # M2, M3
python $RS/ipm_m3_osr_vs_hiprag.py $RUNS $OUT                 # M3
python $RS/ipm_m4_m5_utility.py $RUNS $OUT                    # M4, M5
python $RS/ipm_m6_noise.py $OUT                               # M6
OMP_NUM_THREADS=1 python $RS/ipm_m7_m8_fresh.py $HELD $OUT $BP 2   # M7, M8 (about 2 h at B=1000 on 2 cores; B=400 about 50 min)
python $RS/verify_claims.py $OUT survey/paper                 # M12: LaTeX claims
python $RS/ipm_human_audit_check.py $OUT                      # M1: two-annotator audit agreement
python $RS/ipm_m12_docx_numbers.py "$DOCX" $OUT               # M12: Word tables
python $RS/ipm_m12_reference_audit.py "$DOCX" $OUT/reference_audit.csv   # M12: references (network)
python $RS/ipm_build_summary.py $OUT
python $RS/ipm_make_bundle.py .
