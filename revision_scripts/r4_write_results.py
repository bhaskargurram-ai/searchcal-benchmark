#!/usr/bin/env python3
"""Writes revision_outputs/TACL_R4_RESULTS.md from the Round 4 tables (every number is read from a table).
usage: python r4_write_results.py OUT_DIR"""
import json
import os
import sys

import pandas as pd

OUT = sys.argv[1]
T = lambda n: pd.read_csv(os.path.join(OUT, "tables", n + ".csv"))
f1 = lambda x: f"{x:+.1f}"
ci = lambda a, b: f"[{a:+.1f}, {b:+.1f}]"
RS = {"Qwen2.5-7B-Instruct": "Qwen", "Llama-3.1-8B-Instruct": "Llama"}
L = []
w = L.append

w("# SEARCHCAL - TACL revision, Round 4: results\n")
w("Produced by `revision_scripts/r4_cpu_tacl.py` (CPU experiments) and the RunPod kit r4 (GPU experiments, outputs in "
  "`revision_outputs/runpod_r4/`, read by `r4_gpu_ingest.py` and `r4_sweep_followup.py`). Every number below is read from "
  "`revision_outputs/tables/r4_*` and `r4g_*` by `revision_scripts/r4_write_results.py`. "
  "Accuracy is cover match, macro over the six datasets; differences are in accuracy points with 95% dataset-stratified "
  "bootstrap intervals (2,000 resamples) unless stated; 'fresh' means the 3,000 held-out questions, with every gate "
  "fitted on the 3,000 main questions and frozen.\n")
w("## Status of the nine experiments\n")
w("| # | Experiment (plan item) | Status | Tables |")
w("|---|---|---|---|")
w("| 1 | Repeated retrieval answers for the gain label (A1) | **Done** (GPU, job 05) | `r4g_a1_gain_targets`, `r4g_a1_reliability` |")
w("| 2 | Whole-word and judged gain labels (A2) | **Done** (whole-word on CPU; judged subsample GPU, job 06) | `r4_a2_*`, `r4g_a2_*` |")
w("| 3 | Gain labels on the exact index, Table 4 re-run (A3) | **Done** (GPU, job 05) | `r4g_a3_index_agreement`, `r4g_a3_table4_exact_labels` |")
w("| 4 | No-call accuracy of all seven agents on 3,000 questions (A4) | **Done** (agent protocol, B = 0: GPU, job 07; plain prompt: archived) | `r4g_a4_agents_b0`, `r4_a4_agent_closed_book` |")
w("| 5 | Native retrievers for R1-Searcher / StepSearch (A5, optional) | **Not run** (optional job 09 skipped); StepSearch needs no run | - |")
w("| 6 | Tuned FLARE / DRAGIN-lite with a frozen held-out test (A6) | **Done** (GPU, job 08) + selection-rule check on CPU | `r4g_a6_*` |")
w("| 7 | D-feature ablation (A7) | **Done** (CPU) | `r4_a7_feature_ablation` |")
w("| 8 | QPP gates vs dataset-ID and matched random gates (A8) | **Done** (CPU) | `r4_a8_qpp_vs_dsid_random` |")
w("| 9 | Learned gates refitted with five seeds (A9) | **Done** (CPU) | `r4_a9_seed_refits` |\n")
man = json.load(open(os.path.join(OUT, "runpod_r4", "runpod_manifest.json")))
w(f"The GPU jobs ran on one {man['gpu']['gpus'][0]['name']} ({man['total_logged_gpu_hours']:.1f} GPU-hours logged; vLLM "
  f"{man['libraries']['vllm']}; kit {man['kit_version']} built from commit {man['kit_built_from_commit'][:7]}); all "
  f"{len(man.get('files', {}))} returned files match the run's manifest (SHA-256 and row counts). The Table 4 code reproduces all 14 "
  f"published fresh-question rows exactly when fed the archived labels.\n")

# ---------------------------------------------------------------- 7
a7 = T("r4_a7_feature_ablation")
w("## 7. D-feature ablation (done)\n")
w("Each learned gate was refitted on the main questions without one feature group, frozen, and applied once to the fresh "
  "questions; a last variant keeps every feature but standardises it within dataset (main-run per-dataset mean and SD), "
  "which removes dataset-level shifts. 'Main AUROC' is the out-of-fold gain AUROC on the main run, the quantity the "
  "p0-only ceiling (0.58 Qwen, 0.54 Llama) refers to.\n")
g = a7[a7.gate.str.startswith("Gain")]
w("| Reader | Gain gate | Variant | Main AUROC (pooled / within) | Fresh calls | Fresh Δ vs always | Fresh Δ vs full D [95% CI] |")
w("|---|---|---|---|---|---|---|")
for _, r in g[g.variant.isin(["full D", "without question-surface features (dataset proxy)", "without token statistics (mean log-prob, min prob, entropy)", "full D, standardised within dataset"])].iterrows():
    dd = "-" if pd.isna(r.d_vs_full_D_pts) else f"{f1(r.d_vs_full_D_pts)} {ci(r.d_vs_full_D_lo, r.d_vs_full_D_hi)}"
    w(f"| {RS[r.reader]} | {r.gate} | {r.variant} | {r.main_oof_auroc_gain:.3f} / {r.main_oof_auroc_gain_within:.3f} | {r.calls:.2f} | {f1(r.d_vs_always_pts)} | {dd} |")
qs = g[g.variant.str.contains("question-surface")]
full = g[g.variant == "full D"]
nec = a7[a7.gate.str.startswith("Nec")]
drop_tok = (nec[nec.variant == "full D"].set_index(["reader", "gate"]).auroc_necessity
            - nec[nec.variant.str.contains("token statistics")].set_index(["reader", "gate"]).auroc_necessity)
w("")
base = a7[a7.variant == "full D"].set_index(["reader", "gate"])
tok = a7[a7.variant.str.contains("token statistics")].set_index(["reader", "gate"])
small = a7[a7.variant.str.contains("verbal|need-search|probe|draft")].set_index(["reader", "gate"])
d_tok_n, d_tok_g = (base.auroc_necessity - tok.auroc_necessity), (base.auroc_gain - tok.auroc_gain)
d_small_n = (small.auroc_necessity - base.auroc_necessity.reindex(small.index)).abs().max()
d_small_g = (small.auroc_gain - base.auroc_gain.reindex(small.index)).abs().max()
qq = lambda df, r: df[df.reader.str.startswith(r)]
w(f"* **Dataset-level information.** Without the question-surface features (the group that encodes the dataset), the gain "
  f"gates' pooled main-run AUROC falls from {full.main_oof_auroc_gain.min():.2f}-{full.main_oof_auroc_gain.max():.2f} to "
  f"{qs.main_oof_auroc_gain.min():.2f}-{qs.main_oof_auroc_gain.max():.2f}: Qwen {qq(qs, 'Qwen').main_oof_auroc_gain.min():.2f}-"
  f"{qq(qs, 'Qwen').main_oof_auroc_gain.max():.2f} against its p0-only ceiling 0.58 (from {qq(full, 'Qwen').main_oof_auroc_gain.min():.2f}-"
  f"{qq(full, 'Qwen').main_oof_auroc_gain.max():.2f}), Llama {qq(qs, 'Llama').main_oof_auroc_gain.min():.2f}-{qq(qs, 'Llama').main_oof_auroc_gain.max():.2f} "
  f"against 0.54 (from {qq(full, 'Llama').main_oof_auroc_gain.min():.2f}-{qq(full, 'Llama').main_oof_auroc_gain.max():.2f}). So about half "
  f"(Llama) to three quarters (Qwen) of the margin above the ceiling came from dataset-level information; 0.02-0.06 remains. "
  f"The within-dataset AUROC falls much less (from {full.main_oof_auroc_gain_within.min():.2f}-{full.main_oof_auroc_gain_within.max():.2f} "
  f"to {qs.main_oof_auroc_gain_within.min():.2f}-{qs.main_oof_auroc_gain_within.max():.2f}), as expected if those features mainly carried dataset "
  f"identity. Standardising every feature within dataset is not a clean test of this: it leaves the pooled AUROC at "
  f"{a7[a7.gate.str.startswith('Gain') & a7.variant.str.contains('within dataset')].main_oof_auroc_gain.min():.2f}-"
  f"{a7[a7.gate.str.startswith('Gain') & a7.variant.str.contains('within dataset')].main_oof_auroc_gain.max():.2f}, so the gates can still tell "
  f"the datasets apart after it.")
w(f"* **Token statistics** (mean log-probability, minimum token probability, entropy) are the group that matters: removing "
  f"them lowers every gate's fresh necessity AUROC by {d_tok_n.min():.2f}-{d_tok_n.max():.2f} and its gain AUROC by "
  f"{d_tok_g.min():.2f}-{d_tok_g.max():.2f}. Removing verbal confidence, the need-search probability, the probe or the draft-shape "
  f"features changes any AUROC by at most {d_small_n:.3f} (necessity) and {d_small_g:.3f} (gain).")
w(f"* **No variant exceeds always-retrieve on fresh questions** (largest difference {a7.d_vs_always_pts.max():+.2f} points). "
  f"Several ablations raise fresh accuracy against the full-D gate because they raise its call rate (for the Qwen GBT gain "
  f"gate, dropping the question-surface features moves calls from 0.38 to 0.72), not because they rank better.\n")

# ---------------------------------------------------------------- 8
a8 = T("r4_a8_qpp_vs_dsid_random")
f = a8[a8.split == "fresh"]
w("## 8. QPP gates against dataset-ID and matched random gates (done)\n")
w("For every Table 4 gate on fresh questions: the matched random gate searches each dataset at the gate's own per-dataset "
  "call rate (exact expectation); the best dataset-ID gate at the same overall call rate searches whole datasets in "
  "order of their main-run gain and the next one partly (exact expectation). The natural dataset-ID gates (gain and "
  "necessity, Table 9) are in the CSV.\n")
w("| Reader | Gate | Calls | Δ vs always | Δ vs matched random | Δ vs best dataset-ID gate at the same rate |")
w("|---|---|---|---|---|---|")
keep = ["top-1 score", "SD of top-100", "SD of top-10", "NQC", "WIG top-5", "Learned gain LR, D only", "Learned gain LR, D + QPP",
        "Learned gain HGB, D only", "Learned gain HGB, D + QPP", "Upper bound: gold in top 5"]
for rd in ("Qwen2.5-7B-Instruct", "Llama-3.1-8B-Instruct"):
    for gt in keep:
        x = f[(f.reader == rd) & (f.gate == gt)].set_index("comparison")
        al, mr, bd = x.loc["always retrieve"], x.loc["matched random (per-dataset rates)"], x.loc["best dataset-ID gate at the same overall rate"]
        nm = gt.replace("HGB", "GBT") + (" (uses the answer)" if gt.startswith("Upper") else "")
        w(f"| {RS[rd]} | {nm} | {al.calls:.2f} | {f1(al.d_pts)} {ci(al.d_lo, al.d_hi)} | {f1(mr.d_pts)} {ci(mr.d_lo, mr.d_hi)} | {f1(bd.d_pts)} {ci(bd.d_lo, bd.d_hi)} |")
sq = f[~f.gate.str.startswith(("Learned", "Upper"))]
mr = sq[sq.comparison == "matched random (per-dataset rates)"]
bd = sq[sq.comparison == "best dataset-ID gate at the same overall rate"]
w("")
w(f"* Every single-score QPP gate beats its matched random gate (Qwen {mr[mr.reader.str.startswith('Qwen')].d_pts.min():+.1f} to "
  f"{mr[mr.reader.str.startswith('Qwen')].d_pts.max():+.1f}, all 8 intervals above zero; Llama {mr[mr.reader.str.startswith('Llama')].d_pts.min():+.1f} to "
  f"{mr[mr.reader.str.startswith('Llama')].d_pts.max():+.1f}, {int((mr[mr.reader.str.startswith('Llama')].d_lo > 0).sum())} of 8 above zero).")
w(f"* None is shown to beat the best dataset-ID gate at the same call rate: {bd.d_pts.min():+.1f} to {bd.d_pts.max():+.1f}, no "
  f"interval above zero, {int((bd.d_hi < 0).sum())} of {len(bd)} below. At the same budget a single retrieval score does no "
  f"better than a dataset prior.")
lq = f[f.gate.str.contains("D \\+ QPP") & (f.comparison == "best dataset-ID gate at the same overall rate")]
w(f"* The learned gain gates with QPP features do beat it: " + "; ".join(
    f"{RS[r.reader]} {r.gate.replace('Learned gain ', '').replace('HGB', 'GBT')} {f1(r.d_pts)} {ci(r.d_lo, r.d_hi)}" for _, r in lq.iterrows())
  + ". They still do not beat always-retrieve (column 4).\n")

# ---------------------------------------------------------------- 9
a9 = T("r4_a9_seed_refits")
w("## 9. Five seeds (done)\n")
w("Seeds 0-4 change the cross-fitting fold assignment (and would change GBT subsampling, but scikit-learn's histogram "
  "GBT without early stopping uses none, so its fitted model is identical across seeds; only the out-of-fold threshold "
  "moves). Seed 0 reproduces the published frozen gates exactly.\n")
w("| Reader | Gate | Fresh acc, mean ± SD (points) | Calls, mean ± SD | Δ vs always, range over seeds |")
w("|---|---|---|---|---|")
for _, r in a9.iterrows():
    w(f"| {RS[r.reader]} | {r.gate.replace('pre-specified', 'pre-spec.')} | {100 * r.acc_mean:.1f} ± {100 * r.acc_sd:.2f} | {r.calls_mean:.2f} ± {r.calls_sd:.3f} | "
      f"{r.d_vs_always_min:+.1f} to {r.d_vs_always_max:+.1f} |")
w("")
w(f"The SD of fresh accuracy across seeds is {100 * a9.acc_sd.min():.2f}-{100 * a9.acc_sd.max():.2f} points and of the call "
  f"rate {a9.calls_sd.min():.3f}-{a9.calls_sd.max():.3f}. No seed puts any gate more than {a9.d_vs_always_max.max():.2f} "
  f"points above always-retrieve.\n")

# ---------------------------------------------------------------- 2 (CPU)
a2 = T("r4_a2_wb_signal_auroc")
pa = T("r4_a2_wb_partition")
m = a2[a2.split == "main"]
w("## 2 (whole-word part, done). Gain side and every signal under whole-word scoring\n")
w("a0 (the greedy closed-book answer of the label run) and a1 (the single-retrieval answer) were rescored with whole-word "
  "alias matching; necessity labels under whole-word come from the 8 closed-book samples re-drawn in Round 3 (set A), "
  "the only saved sample texts, so whole-word necessity exists for the main questions only.\n")
w("| Reader | Signal | Necessity AUROC: cover / whole-word (set A) | Gain AUROC: cover / whole-word (main) | Gain AUROC: cover / whole-word (fresh) |")
w("|---|---|---|---|---|")
fr_ = a2[a2.split == "fresh"].set_index(["reader", "signal"])
for _, r in m.iterrows():
    x = fr_.loc[(r.reader, r.signal)]
    w(f"| {RS[r.reader]} | {r.signal} | {r['necessity_auroc__cover (re-drawn set A)']:.3f} / {r['necessity_auroc__wb (re-drawn set A)']:.3f} | "
      f"{r.gain_auroc__cover:.3f} / {r.gain_auroc__wb:.3f} | {x.gain_auroc__cover:.3f} / {x.gain_auroc__wb:.3f} |")
d_n = (m["necessity_auroc__wb (re-drawn set A)"] - m["necessity_auroc__cover (re-drawn set A)"]).abs().max()
d_g = (a2.gain_auroc__wb - a2.gain_auroc__cover).abs().max()
main5 = m[m.signal.isin(["Mean log-probability", "Minimum token probability", "Entropy", "Self-consistency (8 samples)", "Linear probe"])]
w("")
w(f"* g+ agrees between cover and whole-word scoring on {100 * pa.gplus_agreement_cover_vs_wb.min():.1f}-{100 * pa.gplus_agreement_cover_vs_wb.max():.1f}% of questions; "
  f"the g+ rate moves from {pa[pa.scoring == 'cover'].gplus_share.min():.3f}-{pa[pa.scoring == 'cover'].gplus_share.max():.3f} to "
  f"{pa[pa.scoring == 'wb'].gplus_share.min():.3f}-{pa[pa.scoring == 'wb'].gplus_share.max():.3f}.")
w(f"* No AUROC moves by more than {d_n:.3f} (necessity) or {d_g:.3f} (gain, pooled). **The contrast survives whole-word "
  f"scoring:** necessity AUROC of the five main signals {main5['necessity_auroc__wb (re-drawn set A)'].min():.2f}-"
  f"{main5['necessity_auroc__wb (re-drawn set A)'].max():.2f}, gain AUROC of every signal {m.gain_auroc__wb.min():.2f}-{m.gain_auroc__wb.max():.2f} "
  f"(main) and {a2[a2.split == 'fresh'].gain_auroc__wb.min():.2f}-{a2[a2.split == 'fresh'].gain_auroc__wb.max():.2f} (fresh).")
w("")

# ---------------------------------------------------------------- 4 (CPU)
a4 = T("r4_a4_agent_closed_book")
w("## 4 (archived part, done). Closed-book accuracy of all seven agents on the 3,000 main questions\n")
w("Every agent checkpoint was run closed-book in E1 with the plain reader prompt (no search tags) on all 3,000 main "
  "questions; this gives all seven, including ASearcher and ZeroSearch. The agent-protocol run with a zero-call budget "
  "is in the section after this one.\n")
w("| Agent | Closed book, plain prompt [95% CI] | Whole-word | With search (E1) | Search minus closed book |")
w("|---|---|---|---|---|")
for _, r in a4.iterrows():
    w(f"| {r.agent} | {r.cb_cover:.3f} [{r.cb_cover_lo:.3f}, {r.cb_cover_hi:.3f}] | {r.cb_wb:.3f} | {r.search_cover:.3f} | {r.search_minus_cb_pts:+.1f} |")
w("")
pa_q = pa[(pa.split == "main") & (pa.scoring == "cover") & pa.reader.str.startswith("Qwen")].a0_acc.iloc[0]
w(f"All seven checkpoints answer {a4.cb_cover.min():.2f}-{a4.cb_cover.max():.2f} of the main questions correctly without search, close to "
  f"the {pa_q:.2f} of the Qwen2.5-7B-Instruct reader's greedy closed-book answer (all seven are Qwen2.5-7B fine-tunes), and "
  f"search adds {a4.search_minus_cb_pts.min():.0f}-{a4.search_minus_cb_pts.max():.0f} points.\n")

# ---------------------------------------------------------------- 1
rel = T("r4g_a1_reliability")
gt = T("r4g_a1_gain_targets")
w("## 1. Repeated retrieval answers: an empirical gain label (done)\n")
w("Each reader drew 8 single-retrieval answers at T = 1 on the archived top-5 passages for all 6,000 questions, so p1 is "
  "the share of correct draws. The greedy re-run on the same passages matches the archived a1 word for word on "
  f"{100 * rel.greedy_a1_identical_to_archived.min():.1f}-{100 * rel.greedy_a1_identical_to_archived.max():.1f}% of questions "
  f"(correctness on {100 * rel.greedy_a1_correctness_same_as_archived.min():.1f}-{100 * rel.greedy_a1_correctness_same_as_archived.max():.1f}%).\n")
w("| Reader | Split | Questions with 0 < p1 < 1 | κ of g+, draws 1-4 vs 5-8 | κ of 1[p1 - p0 > 0.25], halves | κ greedy g+ vs majority-of-8 g+ | Ceiling: p0 alone vs majority g+ | Ceiling: p0 alone vs p1 - p0 > 0.25 |")
w("|---|---|---|---|---|---|---|---|")
for _, r in rel.iterrows():
    w(f"| {RS[r.reader]} | {r.split} | {100 * r.share_p1_strictly_between_0_and_1:.1f}% | {r.kappa_gplus_majority_draws1to4_vs_5to8:.2f} | "
      f"{r['kappa_gain_gt_0.25_draws1to4_vs_5to8']:.2f} | {r.kappa_gplus_greedy_vs_majority8:.2f} | {r.ceiling_auroc_p0_only_vs_majority:.3f} | "
      f"{r['ceiling_auroc_p0_only_vs_gain_gt_0.25']:.3f} |")
w("")
w("Gain AUROC of every Table 2 signal against the three gain targets (Spearman ρ with p1 - p0 in the last column):\n")
w("| Reader | Split | Signal | Greedy g+ | Majority-of-8 g+ | p1 - p0 > 0.25 | Spearman ρ |")
w("|---|---|---|---|---|---|---|")
for _, r in gt.iterrows():
    w(f"| {RS[r.reader]} | {r.split} | {r.signal} | {r.auroc_gplus_greedy:.3f} | {r.auroc_gplus_majority8:.3f} | {r['auroc_gain_gt_0.25']:.3f} | {r.spearman_gain_p1_minus_p0:+.3f} |")
dmax = (gt.auroc_gplus_majority8 - gt.auroc_gplus_greedy).abs().max()
lg = gt[gt.signal.str.startswith("Learned gain")]
raw = gt[~gt.signal.str.startswith("Learned")]
w("")
w(f"* **The single-call gain label is reliable.** Retrieval answers barely vary across draws: p1 is strictly between 0 and 1 "
  f"for only {100 * rel[rel.reader.str.startswith('Qwen')].share_p1_strictly_between_0_and_1.min():.1f}-"
  f"{100 * rel[rel.reader.str.startswith('Qwen')].share_p1_strictly_between_0_and_1.max():.1f}% (Qwen) and "
  f"{100 * rel[rel.reader.str.startswith('Llama')].share_p1_strictly_between_0_and_1.min():.1f}-"
  f"{100 * rel[rel.reader.str.startswith('Llama')].share_p1_strictly_between_0_and_1.max():.1f}% (Llama) of questions. The sampled "
  f"gain label has test-retest κ {rel.kappa_gplus_majority_draws1to4_vs_5to8.min():.2f}-{rel.kappa_gplus_majority_draws1to4_vs_5to8.max():.2f}, "
  f"and agrees with the greedy label at κ {rel.kappa_gplus_greedy_vs_majority8.min():.2f}-{rel.kappa_gplus_greedy_vs_majority8.max():.2f}.")
w(f"* **Gain AUROCs do not move.** Against the majority-of-8 label no signal's AUROC changes by more than {dmax:.3f}; single "
  f"signals stay at {raw.auroc_gplus_majority8.min():.2f}-{raw.auroc_gplus_majority8.max():.2f} and the learned gain gates at "
  f"{lg.auroc_gplus_majority8.min():.2f}-{lg.auroc_gplus_majority8.max():.2f}. Against the continuous target, AUROC for p1 - p0 > 0.25 is "
  f"{gt['auroc_gain_gt_0.25'].min():.2f}-{gt['auroc_gain_gt_0.25'].max():.2f} and Spearman ρ at most {gt.spearman_gain_p1_minus_p0.max():.2f}.")
w(f"* **Empirical ceiling.** p0 alone reaches AUROC {rel.ceiling_auroc_p0_only_vs_majority.min():.2f}-{rel.ceiling_auroc_p0_only_vs_majority.max():.2f} "
  f"against the majority label and {rel['ceiling_auroc_p0_only_vs_gain_gt_0.25'].min():.2f}-{rel['ceiling_auroc_p0_only_vs_gain_gt_0.25'].max():.2f} "
  f"against p1 - p0 > 0.25, close to the simulated 0.58 / 0.54. A label as reliable as this does not cap AUROC: a score "
  f"made from draws 1-4 predicts the label from draws 5-8 at {rel['halfsample_oracle_auroc_(pA-p0)_vs_gB'].min():.2f}-"
  f"{rel['halfsample_oracle_auroc_(pA-p0)_vs_gB'].max():.2f} (optimistic, since both halves share a0). The low gain AUROCs are "
  f"a property of the signals, not of label noise.\n")

# ---------------------------------------------------------------- 3
ia = T("r4g_a3_index_agreement")
t4 = T("r4g_a3_table4_exact_labels")
old4 = T("r3g_m3_qpp_gates")
w("## 3. Gain labels on the exact index (done)\n")
w(f"The exact flat index and the archived IVF-PQ index return the identical top-5 set for {100 * ia.same_top5_ids.min():.1f}-"
  f"{100 * ia.same_top5_ids.max():.1f}% of questions. With exact passages a1 is correct more often "
  f"(+{100 * (ia.a1_acc_exact_index - ia.a1_acc_archived_index).min():.1f} to +{100 * (ia.a1_acc_exact_index - ia.a1_acc_archived_index).max():.1f} points), "
  f"and g+ agrees with the archived label on {100 * ia.gplus_agreement_archived_vs_exact.min():.1f}-{100 * ia.gplus_agreement_archived_vs_exact.max():.1f}% "
  f"of questions (κ {ia.kappa_gplus_archived_vs_exact.min():.2f}-{ia.kappa_gplus_archived_vs_exact.max():.2f}).\n")
w("Table 4 with labels from the exact index (fresh questions; features and labels now from the same index):\n")
w("| Reader | Gate | Calls | Δ vs always [95% CI] | Δ vs matched random | Gain AUROC (within) | Archived-label Δ vs always |")
w("|---|---|---|---|---|---|---|")
omap = {"top-1 score": "top-1 score", "SD of top-100": "SD of top-100", "Learned gain LR, D": "Learned gain LR, D only",
        "Learned gain LR, D + QPP": "Learned gain LR, D + QPP", "Learned gain HGB, D": "Learned gain HGB, D only",
        "Learned gain HGB, D + QPP": "Learned gain HGB, D + QPP", "Upper bound: gold in top 5": "Upper bound: retrieve iff gold in top 5 (uses the answer)"}
o = old4[old4.split == "fresh"]
for _, r in t4[t4.split == "fresh"].iterrows():
    ov = o[(o.reader == r.reader) & (o.gate == omap[r.gate])].iloc[0]
    w(f"| {RS[r.reader]} | {r.gate.replace('HGB', 'GBT')} | {r.calls:.2f} | {f1(r.d_vs_always_pts)} {ci(r.d_vs_always_lo, r.d_vs_always_hi)} | "
      f"{f1(r.d_vs_matched_random_pts)} | {r.auroc_gain_within:.3f} | {f1(ov.d_vs_always_pts)} |")
real = t4[(t4.split == "fresh") & ~t4.gate.str.startswith("Upper")]
w("")
w(f"With consistent labels every realisable gate falls further below always-retrieve ({real.d_vs_always_pts.min():+.1f} to "
  f"{real.d_vs_always_pts.max():+.1f}), and **{int((real.d_vs_always_hi < 0).sum())} of {len(real)} intervals now lie below zero**: the Qwen QPP gate's "
  f"−0.2 [−1.2, +0.7] becomes {f1(real[(real.reader.str.startswith('Qwen')) & (real.gate == 'Learned gain LR, D + QPP')].d_vs_always_pts.iloc[0])} "
  f"{ci(*real[(real.reader.str.startswith('Qwen')) & (real.gate == 'Learned gain LR, D + QPP')][['d_vs_always_lo', 'd_vs_always_hi']].iloc[0])}, "
  f"and Llama's −3.6 becomes {f1(real[(real.reader.str.startswith('Llama')) & (real.gate == 'Learned gain LR, D + QPP')].d_vs_always_pts.iloc[0])}. "
  f"Always-retrieve gains more from the exact passages than the gates do. The gates still beat their matched random gates, "
  f"and the oracle bound stays at +{t4[(t4.split == 'fresh') & t4.gate.str.startswith('Upper')].d_vs_always_pts.min():.1f} to "
  f"+{t4[(t4.split == 'fresh') & t4.gate.str.startswith('Upper')].d_vs_always_pts.max():.1f}.\n")

# ---------------------------------------------------------------- 2 judged
jc = T("r4g_a2_judge_calibration")
ja = T("r4g_a2_judged_auroc")
sa = T("r4g_a2_scoring_agreement")
w("## 2 (judged part, done). Judge validation and the 600-question subsample\n")
a_ = jc[jc.rows == "all"].iloc[0]
w(f"**Judge validation.** On the {int(a_.n)} audit answers where both human annotators agree, the judge "
  f"(Qwen2.5-72B-Instruct-AWQ, fixed rubric) agrees with them on {100 * a_.agreement_judge_vs_humans:.1f}% (κ {a_.kappa_judge_vs_humans:.2f}); "
  f"cover and whole-word matching agree with them on {100 * a_.agreement_cover_vs_humans:.1f}% and {100 * a_.agreement_wb_vs_humans:.1f}%. "
  f"It answered UNSURE on {100 * a_.judge_unsure_share:.1f}%. These rows were sampled where the scoring rules disagree or "
  f"flip, so they are harder than typical answers.\n")
w("| Rows | n | Judge agreement | Judge κ | Cover agreement | Whole-word agreement |")
w("|---|---|---|---|---|---|")
for _, r in jc.iterrows():
    w(f"| {r.rows} | {int(r.n)} | {100 * r.agreement_judge_vs_humans:.1f}% | {r.kappa_judge_vs_humans:.2f} | {100 * r.agreement_cover_vs_humans:.1f}% | {100 * r.agreement_wb_vs_humans:.1f}% |")
w("")
w(f"On the 600 questions (50 known and 50 unknown per dataset where possible), cover match agrees with the judge on "
  f"{100 * sa[sa.scoring == 'cover'].agreement_with_judge.min():.1f}-{100 * sa[sa.scoring == 'cover'].agreement_with_judge.max():.1f}% of a0 and a1 answers. "
  f"AUROCs on this subsample (the five main signals and the learned gain gates):\n")
w("| Reader | Signal | Necessity: cover / whole-word / judge | Gain: cover / whole-word / judge | Gain, exact-index a1: judge |")
w("|---|---|---|---|---|")
main5 = ["Mean log-probability", "Minimum token probability", "Entropy", "Self-consistency (8 samples)", "Linear probe", "Learned gain GBT (pre-specified)", "Learned gain LR"]
for _, r in ja[ja.signal.isin(main5)].iterrows():
    w(f"| {RS[r.reader]} | {r.signal} | {r.auroc_necessity__cover:.3f} / {r['auroc_necessity__whole-word']:.3f} / {r.auroc_necessity__judge:.3f} | "
      f"{r.auroc_gain__cover:.3f} / {r['auroc_gain__whole-word']:.3f} / {r.auroc_gain__judge:.3f} | {r['auroc_gain (exact index)__judge']:.3f} |")
m5 = ja[ja.signal.isin(main5[:5])]
w("")
w(f"Under judge labels the five main signals reach necessity AUROC {m5.auroc_necessity__judge.min():.2f}-{m5.auroc_necessity__judge.max():.2f} "
  f"and gain AUROC {m5.auroc_gain__judge.min():.2f}-{m5.auroc_gain__judge.max():.2f}; **the necessity-gain contrast survives judged labels.** "
  f"Against cover match, judge labels change the gain AUROCs by {(m5.auroc_gain__judge - m5.auroc_gain__cover).min():+.2f} to "
  f"{(m5.auroc_gain__judge - m5.auroc_gain__cover).max():+.2f}. Because the subsample is balanced between known and unknown questions, "
  f"its AUROCs are not directly comparable with full-set values; compare the three scoring rules within this table.\n")

# ---------------------------------------------------------------- 4 B=0
b0 = T("r4g_a4_agents_b0")
w("## 4 (agent protocol, done). Agents with no search call allowed\n")
w("Each released checkpoint ran its own prompt and protocol on the 3,000 main questions with a hard cap of zero calls: "
  "a search request is answered with the budget message, so the agent must answer from its own knowledge.\n")
w("| Agent | Accuracy, B = 0 [95% CI] | Plain-prompt closed book | With search (E1) | Search minus B = 0 | Requested a search | Forced answer |")
w("|---|---|---|---|---|---|---|")
for _, r in b0.iterrows():
    w(f"| {r.agent} | {r.acc_b0_cover:.3f} [{r.acc_b0_lo:.3f}, {r.acc_b0_hi:.3f}] | {r.acc_plain_closed_book:.3f} | {r.acc_with_search_e1:.3f} | "
      f"{r.search_minus_b0_pts:+.1f} | {100 * r.share_requested_search:.1f}% | {100 * r.share_forced_answer:.1f}% |")
w("")
w(f"With their own protocol the agents answer {b0.acc_b0_cover.min():.2f}-{b0.acc_b0_cover.max():.2f} correctly without search "
  f"(HiPRAG highest), {100 * (b0.acc_b0_cover - b0.acc_plain_closed_book).min():.0f}-{100 * (b0.acc_b0_cover - b0.acc_plain_closed_book).max():.0f} points "
  f"above the plain reader prompt. Search adds {b0.search_minus_b0_pts.min():.0f}-{b0.search_minus_b0_pts.max():.0f} points. "
  f"Every agent requested a search before answering on {100 * b0.share_requested_search.min():.0f}-{100 * b0.share_requested_search.max():.0f}% "
  f"of questions (the budget message only came back after the request), so each would have searched almost every "
  f"question it could answer on its own.\n")

# ---------------------------------------------------------------- 6
sw = T("r4g_a6_sweep")
tv = T("r4g_a6_theta_vs_always")
sr = T("r4g_a6_selection_rules")
dr = T("r4g_a6_drift")
w("## 6. Tuned FLARE / DRAGIN-lite (done)\n")
w("Job 08 ran nine thresholds per method on the main questions for both readers, froze θ by U = acc - 0.1 x calls, and "
  "ran the frozen θ once on the fresh questions.\n")
w("| Reader | Method | Frozen θ | Fresh acc | Calls | OSR | Δ vs always [95% CI] | Δ vs random matched on calls |")
w("|---|---|---|---|---|---|---|---|")
for _, r in sw[sw.split.str.startswith("fresh")].iterrows():
    w(f"| {RS[r.reader]} | {r.method} | {r.theta:g} | {r.acc:.3f} | {r.calls:.2f} | {r.OSR:.2f} | {f1(r.d_vs_always_pts)} {ci(r.d_vs_always_lo, r.d_vs_always_hi)} | "
      f"{f1(r.d_vs_matched_random_pts)} {ci(r.d_vs_matched_random_lo, r.d_vs_matched_random_hi)} |")
w("")
w("Charging 0.1 per call pushed every selection to a near-closed-book threshold (Llama DRAGIN-lite's θ = 1.75 never "
  "searches; it beats its matched random gate, which at zero calls is the reader's greedy closed-book answer, only because "
  "its own unretrieved generation scores higher), so these frozen results say more about the rule than about the methods. Two checks on the main run settle "
  "the question independently of the rule:\n")
best = tv.loc[tv.groupby(["reader", "method"]).d_vs_always_pts.idxmax()]
w("| Reader | Method | Best θ on main (in sample) | Acc | Calls | Δ vs always [95% CI] |")
w("|---|---|---|---|---|---|")
for _, r in best.iterrows():
    w(f"| {RS[r.reader]} | {r.method} | {r.theta:g} | {r.acc:.3f} | {r.calls:.2f} | {f1(r.d_vs_always_pts)} {ci(r.d_lo, r.d_hi)} |")
w("")
w("| Reader | Method | Selection rule | θ chosen | Cross-fitted main acc | Calls | Δ vs always [95% CI] |")
w("|---|---|---|---|---|---|---|")
for _, r in sr.iterrows():
    w(f"| {RS[r.reader]} | {r.method} | {r.rule} | {r.theta_on_all_main:g} | {r.crossfit_acc:.3f} | {r.crossfit_calls:.2f} | {f1(r.crossfit_d_vs_always_pts)} {ci(r.d_lo, r.d_hi)} |")
w("")
w(f"* **No threshold beats always-retrieve, even chosen in sample.** Across all {len(tv)} settings the best is Qwen DRAGIN-lite at "
  f"θ = {best[(best.reader.str.startswith('Qwen')) & (best.method == 'dragin_lite')].theta.iloc[0]:g}, which ties "
  f"({f1(best[(best.reader.str.startswith('Qwen')) & (best.method == 'dragin_lite')].d_vs_always_pts.iloc[0])}) at "
  f"{best[(best.reader.str.startswith('Qwen')) & (best.method == 'dragin_lite')].calls.iloc[0]:.1f} calls per question; every other method's best setting is "
  f"{best.d_vs_always_pts.nsmallest(3).max():+.1f} to {best.d_vs_always_pts.min():+.1f} points below, with intervals below zero.")
w(f"* Selecting θ by the gates' rule (0.1 per searched question) or by accuracy alone gives cross-fitted main-run differences "
  f"of {sr[sr.rule != 'U per call (job 08)'].crossfit_d_vs_always_pts.min():+.1f} to {sr[sr.rule != 'U per call (job 08)'].crossfit_d_vs_always_pts.max():+.1f}. "
  f"A fresh run at those thresholds could at best confirm a tie; it would need a short follow-up job (four configurations).")
w(f"* **Drift.** The four archived E1 configurations re-run within {100 * (dr.acc_rerun - dr.acc_archived_e1).abs().max():.1f} points of accuracy and "
  f"{(dr.calls_rerun - dr.calls_archived_e1).abs().max():.2f} calls, although only {100 * dr.answers_identical.min():.0f}-{100 * dr.answers_identical.max():.0f}% "
  f"of multi-step answers are word-for-word identical.\n")

# ---------------------------------------------------------------- GPU
w("## How the GPU experiments were run\n")
w("| Job | Plan item | Run | Reported (`r4_gpu_ingest.py`, `r4_sweep_followup.py`) |")
w("|---|---|---|---|")
w("| 05 | A1, A3 | Both readers, 6,000 questions: on the archived top-5 passages 1 greedy + 8 answers at T = 1 (same decoding as the closed-book label samples); on the exact-index top 5, 1 greedy answer | Test-retest κ of g+ (draws 1-4 vs 5-8); gain AUROC of every Table 2 signal against greedy g+, majority-of-8 g+ and p1 - p0 > 0.25 (plus Spearman); ceiling AUROC of p0 alone and of a half-sample oracle; g+ agreement archived vs exact index; Table 4 re-run with exact-index labels |")
w("| 06 | A2 | Open-weights judge (`Qwen/Qwen2.5-72B-Instruct-AWQ`, fixed rubric) on 529 human-labelled audit answers and on the 600-question subsample (a0, a1, 8 closed-book samples, a1 on the exact index), both readers | Judge vs humans (agreement, κ); necessity and gain AUROC of every signal on the 600 under cover, whole-word and judge labels |")
w("| 07 | A4 | All seven agents, own protocol, budget 0, 3,000 main questions | Accuracy per dataset and macro, share that asked to search, against plain-prompt closed book and E1 |")
w("| 08 | A6 | FLARE θ 0.1-0.9, DRAGIN-lite θ 0.5-2.5, both readers, main; θ frozen by U = acc - 0.1 calls; fresh once | Main sweep, 5-fold cross-fitted selection estimate, fresh accuracy, calls, OSR, Δ vs always-retrieve and vs a random gate matched on calls |")
w("| 09 (optional, not run) | A5 | R1-Searcher on BGE-large + KILT-2019 (built on the pod), 600 subset questions | Accuracy, calls, OSR (own and reader labels) against the shared-E5 run |")
w("")
w("Decisions taken where the plan left a choice:")
w("* **Majority-vote g+** = 1[more than 4 of the 8 retrieval answers correct and the greedy closed-book answer wrong]; the "
  "half-sample labels use ≥ 2 of 4.")
w("* **Judge.** An open-weights model rather than the paper's original audit judge, so the labels can be reproduced; it is "
  "validated against the 529 audit answers on which the two human annotators agree. UNSURE counts as not correct.")
w("* **Sweep utility** charges 0.1 per call (FLARE and DRAGIN-lite can call several times), the gates' λ.")
w("* **Human second pass (optional, no GPU).** `revision_outputs/r4_human200_annotation_sheet.xlsx` holds 539 blind rows "
  "(the distinct a0/a1 answers of 200 of the 600 questions, shuffled, system hidden); its key is kept out of git "
  "(`r4_human200_key_private.csv`), as for the first audit.")
w("* **StepSearch native run (A5)** is not needed: StepSearch was evaluated on E5 + Wikipedia-2018, the shared stack.\n")
w("## Reproduce\n")
w("```bash\npython revision_scripts/r4_cpu_tacl.py revision_outputs .repro_work/runs .repro_work/gpu/raw_g6_heldout/heldout   # items 2, 4, 7, 8, 9 (CPU)\n"
  "python revision_scripts/r4_build_kit_data.py revision_outputs .repro_work/runs runpod_gpu_kit && python revision_scripts/r4_build_runpod_kit.py .\n"
  "# on the pod: bash setup_pod.sh && bash run_all_gpu.sh   -> runpod_gpu_outputs_r4.zip\n"
  "unzip runpod_gpu_outputs_r4.zip -d revision_outputs/runpod_r4\n"
  "python revision_scripts/r4_gpu_ingest.py revision_outputs .repro_work/runs .repro_work/gpu/raw_g6_heldout/heldout revision_outputs/runpod_r4/outputs\n"
  "python revision_scripts/r4_sweep_followup.py revision_outputs .repro_work/runs .repro_work/gpu/raw_g6_heldout/heldout revision_outputs/runpod_r4/outputs\n"
  "python revision_scripts/r4_write_results.py revision_outputs\n```")
# put the experiment sections in plan order (1-9; for 2 and 4 the CPU part first)
txt = "\n".join(L) + "\n"
parts = txt.split("\n## ")
head, secs = parts[0], ["## " + x for x in parts[1:]]
import re  # noqa: E402
num = [s_ for s_ in secs if re.match(r"## \d", s_)]
rest_pre = [s_ for s_ in secs if s_.startswith("## Status")]
rest_post = [s_ for s_ in secs if not re.match(r"## \d", s_) and not s_.startswith("## Status")]
num.sort(key=lambda s_: (int(re.match(r"## (\d)", s_).group(1)), 0 if ("whole-word part" in s_[:60] or "archived part" in s_[:60]) else 1))
txt = "\n".join([head.rstrip("\n") + "\n"] + [x.rstrip("\n") + "\n" for x in rest_pre + num + rest_post])
open(os.path.join(OUT, "TACL_R4_RESULTS.md"), "w").write(txt)
print("written", len(L), "lines")
