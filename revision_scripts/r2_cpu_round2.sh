#!/usr/bin/env bash
# IP&M Round 2: CPU-only analyses (no GPU inference, no model calls). About 5 minutes on 2 cores.
# Needs the unpacked runs (./reproduce.sh --frames writes .repro_work/runs and the G6 fresh runs) and the frames.
set -euo pipefail
cd "$(dirname "$0")/.."
RS=revision_scripts; OUT=revision_outputs; WORK=.repro_work
RUNS=$WORK/runs; HELD=$WORK/gpu/raw_g6_heldout/heldout; G1=$WORK/gpu/raw_g1
if [ ! -d "$G1/e5_abst2x2" ]; then
  mkdir -p "$G1"
  python3 -c "import tarfile; tarfile.open('$OUT/gpu_v5/raw/raw_g1_e5_abst2x2.tgz').extractall('$G1', filter='data')"
fi
rm -f $WORK/r2_frames.pkl                                       # rebuilt by the first script
export OMP_NUM_THREADS=2
python3 $RS/r2_m3_qpp_rules.py $OUT $RUNS $HELD                  # M3: QPP proxy, multi-hop rule, popularity gate
python3 $RS/r2_m4_per_dataset.py $OUT $RUNS $HELD                # M4: per-dataset gates vs always-retrieve
python3 $RS/r2_m2_noise.py $OUT $RUNS $HELD                      # M2: gain-label noise simulation
python3 $RS/r2_m11_degradation.py $OUT $RUNS                     # M11: per-question retriever degradation
python3 $RS/r2_m13_tests_compute.py $OUT $RUNS $HELD $G1         # M13: McNemar/bootstrap; compute log; hyperparameters
python3 $RS/r2_m1_wb_vs_cover.py $OUT                            # M1: whole-word vs cover
python3 $RS/r2_figures.py $OUT $G1                               # Figures 2, 3, 6, 8 (Okabe-Ito)
python3 $RS/r2_build.py .                                        # summary, manifest, ZIP
