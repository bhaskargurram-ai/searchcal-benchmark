#!/usr/bin/env python3
"""R3 Part A: r3_cpu_summary.json from the R3 tables (CPU only).

usage: python r3_summary.py OUT_DIR
"""
import json
import os
import sys

import pandas as pd

OUT = sys.argv[1]
TAB = os.path.join(OUT, "tables")
rd = lambda n: pd.read_csv(os.path.join(TAB, n + ".csv"))
r = lambda x, k=3: None if pd.isna(x) else round(float(x), k)

A = rd("r3_m2_within_dataset_gain_auroc")
m2 = [{"split": x.split, "reader": x.reader, "signal": x.signal, "pooled": r(x.gain_auroc_pooled), "macro_within": r(x.gain_auroc_macro_within),
       "macro_ci": [r(x.macro_lo), r(x.macro_hi)], "pooled_minus_macro": r(x.pooled_minus_macro)} for x in A.itertuples()]
L = rd("r3_m3_learned_vs_datasetid")
pre = L[(L.metric == "cover") & L.learned_gate.str.contains("pre-specified")]
m3 = [{"reader": x.reader, "vs": x.dataset_id_gate, "comparison": x.comparison, "calls_learned": r(x.calls_learned),
       "calls_dataset_id": r(x.calls_dataset_id), "d_pts": r(x.d_pts, 2), "ci": [r(x.d_lo, 2), r(x.d_hi, 2)], "p_mcnemar": r(x.p_mcnemar, 4)}
      for x in pre.itertuples()]
S = rd("r3_m7_threshold_stability")
m7 = [{"reader": x.reader, "gate": x.gate, "calls_fresh_full": r(x.calls_fresh_full), "calls_fresh_q025_q975": [r(x.calls_fresh_q025), r(x.calls_fresh_q975)],
       "calls_fresh_sd": r(x.calls_fresh_sd), "calls_cv_q025_q975": [r(x.calls_cv_q025), r(x.calls_cv_q975)],
       "d_vs_always_q025_q975_pts": [r(x.d_vs_always_pts_q025, 2), r(x.d_vs_always_pts_q975, 2)], "refits": int(x.refits)} for x in S.itertuples()]
av = json.load(open(os.path.join(OUT, "r3_m1_m11_summary.json")))
summary = {
    "round": "IP&M Round 3 (v7), Part A: CPU only, no GPU inference and no model calls",
    "M2_within_dataset_gain_auroc": m2,
    "M3_pre_specified_gate_vs_dataset_id": m3,
    "M7_threshold_stability": m7,
    "M1_wb_primary": {"label_sample_texts_archived": av["label_sample_texts_archived"], "label_fields": av["label_fields"],
                      "note": "whole-word scoring of every answer; K/A/U from the archived 8-sample cover counts until RunPod job 02"},
    "M11_gold_in_topk": {"passage_text_saved": av["e3_passage_text_saved"], "doc_ids_saved": av["e3_doc_ids_saved"],
                         "transcripts_with_injected_passages_max_share": av["e3_transcripts_with_injected_passages_max_share"],
                         "computed_by": "runpod_gpu_kit/01_qpp_retrieval_scores.py (part B)"},
    "runpod_kit": "searchcal_runpod_gpu_kit.zip (built by revision_scripts/r3_build_runpod_kit.py; not tracked)",
}
json.dump(summary, open(os.path.join(OUT, "r3_cpu_summary.json"), "w"), indent=1)
print(json.dumps({k: v for k, v in summary.items() if k in ("M3_pre_specified_gate_vs_dataset_id",)}, indent=1))
