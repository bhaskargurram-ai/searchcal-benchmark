#!/usr/bin/env python3
"""R2: summary JSON, manifest and the lightweight ZIP bundle for the Round 2 CPU analyses.

usage: python r2_build.py REPO_ROOT
"""
import json
import os
import sys
import zipfile

import pandas as pd

ROOT = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else ".")
OUT = os.path.join(ROOT, "revision_outputs")
TAB = os.path.join(OUT, "tables")
FIGD = os.path.join(OUT, "figures", "r2_refreshed")
rd = lambda n: pd.read_csv(os.path.join(TAB, n + ".csv"))
js = lambda n: json.load(open(os.path.join(OUT, n)))
r = lambda x, k=3: round(float(x), k)

# ------------------------------------------------------------------ key findings, computed from the tables
m3 = rd("r2_m3_qpp_and_rule_baselines")
q = m3[m3.gate.str.startswith("QPP")]
mh = m3[m3.gate.str.startswith("Retrieve iff")]
pop = m3[m3.gate.str.startswith("PopQA popularity")]
m4 = rd("r2_m4_per_dataset_summary")
m4c = m4[m4.metric == "cover"]
m2 = rd("r2_m2_gain_noise_summary")
m2d = rd("r2_m2_gain_noise_simulation")
lg = m2d[m2d.signal.str.contains("learned:g") & m2d.scenario.str.startswith("reader answers")]
m11 = rd("r2_m11_per_question_degradation")
m11a = m11[(m11.dataset == "all four") & ~m11.system.str.contains("single retrieval")]
agents = m11a[m11a.system.isin(["HiPRAG", "R1-Searcher", "Search-R1", "Qwen, prompted agent"]) & ~m11a.retriever.str.startswith("BM25 + E5")]
mc = rd("r2_mcnemar_and_paired_boot")
cp = rd("r2_compute_summary")
m1 = js("r2_m1_summary.json")
findings = {
    "M3_retrieval_side": {
        "score_based_qpp_available": False,
        "why": "single-step runs save only the top-5 passage IDs, no retrieval scores; the corpus is not in the repository",
        "passage_id_proxy_auroc_F_vs_H_within_U": [r(q.auroc_F_vs_H_within_U.min()), r(q.auroc_F_vs_H_within_U.max())],
        "passage_id_proxy_d_vs_always_pts": [r(q.d_vs_always_pts.min(), 2), r(q.d_vs_always_pts.max(), 2)],
        "multi_hop_rule_d_vs_always_pts": [r(mh.d_vs_always_pts.min(), 2), r(mh.d_vs_always_pts.max(), 2)],
        "multi_hop_rule_d_vs_random_same_overall_rate_pts": [r(mh.d_vs_random_same_overall_rate_pts.min(), 2), r(mh.d_vs_random_same_overall_rate_pts.max(), 2)],
        "popqa_popularity_gate_calls": [r(pop.calls.min()), r(pop.calls.max())],
        "popqa_popularity_gate_d_vs_always_pts": [r(pop.d_vs_always_pts.min(), 2), r(pop.d_vs_always_pts.max(), 2)],
        "popqa_popularity_auroc_necessity": [r(pop.auroc_necessity.min()), r(pop.auroc_necessity.max())]},
    "M4_per_dataset": {
        "cells_where_a_gate_beats_always_ci": m4c[m4c.gates_beating_always_ci > 0][["split", "reader", "dataset", "gates_beating_always_ci", "best_d_vs_always_pts"]].to_dict("records"),
        "triviaqa_best_d_vs_always_pts": m4c[m4c.dataset == "triviaqa"][["split", "reader", "best_d_vs_always_pts", "gates_beating_always_ci"]].to_dict("records")},
    "M2_noise": {
        "mean_change_in_auroc_by_scenario": m2[["reader", "scenario", "mean_change", "max_abs_change"]].round(4).to_dict("records"),
        "learned_gain_gates_change_reader_rates": [r(lg.change.min()), r(lg.change.max())],
        "reader_audit_rates": js("r2_m2_summary.json")["reader_rates"]},
    "M11_degradation": {
        "agents_and_prompted_agent_d_calls_bm25_or_degraded": [r(agents.d_calls.min()), r(agents.d_calls.max())],
        "ircot_d_calls_degraded": r(m11a[(m11a.system == "Qwen, IRCoT") & m11a.retriever.str.startswith("E5-degraded")].d_calls.iloc[0]),
        "share_questions_calls_changed": [r(1 - m11a.share_calls_same.max()), r(1 - m11a.share_calls_same.min())],
        "spearman_accdrop_vs_dcalls": [r(m11a.spearman_accdrop_vs_dcalls.min()), r(m11a.spearman_accdrop_vs_dcalls.max())]},
    "M13_tests": {"contrasts": len(mc), "same_conclusion_all_three_tests": int(mc.same_conclusion.sum()),
                  "disagreements": mc[~mc.same_conclusion][["table", "reader", "gate", "contrast", "p_t", "p_boot", "p_mcnemar"]].round(4).to_dict("records")},
    "compute_logged": {"records": int(cp[cp.experiment == "all logged"].records.iloc[0]),
                       "tokens": int(cp[cp.experiment == "all logged"].total_tokens.iloc[0]),
                       "retrieval_calls": int(cp[cp.experiment == "all logged"].retrieval_calls.iloc[0]),
                       "records_with_timestamp": int(cp[cp.experiment == "all logged"].records_with_timestamp.iloc[0]),
                       "gpu_hours": None},
    "M1_wb_vs_cover": m1,
}
summary = {"round": "IP&M Round 2, CPU only (no GPU inference, no model calls)", "findings": findings,
           "notes": ["Score-based QPP (top-1 score, margin, NQC) cannot be computed from the saved runs; a passage-ID proxy is reported as exploratory.",
                     "The degraded retriever replaces each top-k slot with probability 0.5 by an E5 passage from ranks 20-50 (topical distractors), not a random passage.",
                     "DRAGIN-lite's code uses the maximum token entropy without the position weight that its docstring mentions.",
                     "No run record holds a timestamp; GPU-hours were not recorded and are not reported.",
                     "K/A/U labels stay cover-match labels in every metric view."]}
with open(os.path.join(OUT, "r2_cpu_summary.json"), "w") as f:
    json.dump(summary, f, indent=1, default=lambda o: None if o != o else o)

# ------------------------------------------------------------------ manifest
MAP = [
    ("M3", "tables/r2_m3_qpp_and_rule_baselines.*", "Sections 6.2-6.3; new supplement table", "Passage-ID QPP proxy, retrieve-iff-multi-hop rule, PopQA popularity gate (PopQA only) with references; main (cross-fitted) and fresh (frozen), both readers: necessity, gain and F-vs-H AUROC, accuracy [95% CI], calls, differences from always-retrieve and matched random gates."),
    ("M3", "tables/r2_m3_feature_availability.*", "Section 6.2 text", "Which retrieval-side features the saved runs contain (no retrieval scores; passage IDs; PopQA s_pop)."),
    ("M4", "tables/r2_m4_per_dataset_gates.*", "Table 9; new supplement table", "Per dataset: accuracy [95% CI], calls, difference from always-retrieve [95% CI] for closed book, always, 4 learned gates, mean-logprob gate, 2 dataset-ID gates; main and fresh; cover and wb; both readers."),
    ("M4", "tables/r2_m4_per_dataset_summary.*", "Section 6.3 text", "Per dataset and reader: how many gates beat or lose to always-retrieve (CI), best difference; high (TriviaQA) vs low (PopQA, MuSiQue) closed-book datasets."),
    ("M2", "tables/r2_m2_gain_noise_simulation.*", "Section 6.4 (g+ ceiling)", "AUROC of each signal against g+ with audited cover-match errors corrected in a0 and/or a1 (500 draws), against the observed labels."),
    ("M2", "tables/r2_m2_gain_noise_summary.*", "Section 6.4 text", "Mean and largest AUROC change per scenario and reader."),
    ("M11", "tables/r2_m11_per_question_degradation.*", "Figure 9; Section 6.7", "Per-question paired call change under BM25, BM25+E5 rerank, E5-degraded vs E5 [95% CI]; shares up/down/same; accuracy change; Spearman of accuracy drop vs call change."),
    ("M13", "tables/r2_mcnemar_and_paired_boot.*", "Tables 8 and 9", "t-test, paired bootstrap and exact McNemar p for each gate vs always-retrieve and vs random (McNemar over 1,000 random realisations)."),
    ("Minor", "tables/r2_compute_summary.*", "Compute statement", "Logged prompt/generated tokens, records and retrieval calls per experiment and model; no timestamps exist."),
    ("Q8", "tables/r2_baseline_hyperparams.*", "Section 5 / supplement", "FLARE and DRAGIN-lite thresholds, triggers, queries, k, caps and decoding, with the source line."),
    ("M1", "tables/r2_m1_wb_vs_cover_diffs.*", "Tables 6, 9, 11", "Each quantity under cover and whole-word match, its change, rank change and whether a conclusion changes."),
    ("Pres.", "tables/r2_fig8_abstention_points.*", "Figure 8", "Abstention rates, unanswerable share of answered and coverage, with and without the instruction (from raw G1 runs)."),
    ("Pres.", "figures/r2_refreshed/fig2_accuracy_vs_calls.{png,pdf}", "Figure 2", "Okabe-Ito palette; gain (diamond) vs necessity (square) gates; legend below the panels."),
    ("Pres.", "figures/r2_refreshed/fig3_signal_discrimination_calibration.{png,pdf}", "Figure 3", "AUROC for necessity and gain; reliability with ECE; shared legend below."),
    ("Pres.", "figures/r2_refreshed/fig6_over_under_search_and_harm.{png,pdf}", "Figure 6", "Reader-based methods and released agents in separate panels (a-b, c-d)."),
    ("Pres.", "figures/r2_refreshed/fig8_abstention.{png,pdf}", "Figure 8", "Without (open) and with (filled) instruction; labels clear of arrows; legend below panel a."),
]
lines = ["# IP&M Round 2 CPU analyses: manifest", "",
         "Produced by `revision_scripts/r2_cpu_round2.sh` from the released per-question runs (no GPU, no model call). "
         "Accuracy is cover match unless a file says otherwise; intervals are 95%. Section, table and figure numbers refer to "
         "`manuscript/SEARCHCAL_manuscript_IPM_v4.docx`.", "",
         "| Comment | File (under revision_outputs/) | Updates | Content |", "|---|---|---|---|"]
lines += [f"| {a} | `{b}` | {c} | {d} |" for a, b, c, d in MAP]
lines += ["", "## Read before using", ""] + [f"* {n}" for n in summary["notes"]]
lines += ["* The QPP proxy needs the retrieval step (not the reading call) before deciding; its call count is reading calls.",
          "* M4 main decisions are cross-validated; fresh decisions come from gates fitted once on all main questions. The fresh mean-logprob gate uses a threshold chosen on all main questions by the same lambda = 0.1 rule.",
          "* M2 reader audit rates rest on 51 (cover-1/EM-0) and 16 (cover-0/EM-0) human-consensus rows; the pooled rate rests on 132.",
          "* Figure 8 numbers are recomputed from the raw G1 runs and checked against `gpu_v6_check/g1_recomputed.csv`.", ""]
open(os.path.join(OUT, "R2_MANIFEST.md"), "w").write("\n".join(lines))

# ------------------------------------------------------------------ bundle
z = os.path.join(ROOT, "searchcal_cpu_round2_bundle.zip")
files = [os.path.join(OUT, "R2_MANIFEST.md"), os.path.join(OUT, "r2_cpu_summary.json")]
files += sorted(os.path.join(TAB, f) for f in os.listdir(TAB) if f.startswith("r2_"))
files += sorted(os.path.join(FIGD, f) for f in os.listdir(FIGD))
RS = os.path.join(ROOT, "revision_scripts")
files += sorted(os.path.join(RS, f) for f in os.listdir(RS) if f.startswith("r2_") and f.endswith((".py", ".sh")))
with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as zf:
    for f in files:
        zf.write(f, os.path.relpath(f, ROOT))
names = zipfile.ZipFile(z).namelist()
assert not any(n.startswith(".git") or ".repro_work" in n or n.endswith((".pkl", ".tgz", ".xz", ".jsonl")) for n in names)
print(z, f"{os.path.getsize(z) / 1e6:.2f} MB", len(names), "files")
for n in names:
    print("  ", n)
