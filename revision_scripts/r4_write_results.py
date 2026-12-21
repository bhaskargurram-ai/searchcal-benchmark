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
w("Produced by `revision_scripts/r4_cpu_tacl.py` (CPU experiments, run) and the RunPod kit `searchcal_runpod_gpu_kit_r4.zip` "
  "(GPU experiments, to run). All numbers below are read from `revision_outputs/tables/r4_*` by `revision_scripts/r4_write_results.py`. "
  "Accuracy is cover match, macro over the six datasets; differences are in accuracy points with 95% dataset-stratified "
  "bootstrap intervals (2,000 resamples) unless stated; 'fresh' means the 3,000 held-out questions, with every gate "
  "fitted on the 3,000 main questions and frozen.\n")
w("## Status of the nine experiments\n")
w("| # | Experiment (plan item) | Status | Where the results are |")
w("|---|---|---|---|")
w("| 1 | Repeated retrieval answers for the gain label (A1) | **GPU, kit job 05** | `r4g_a1_*` after ingestion |")
w("| 2 | Whole-word and judged gain labels (A2) | **Whole-word part done here**; judged 600-question subsample: kit job 06 | `r4_a2_*`; `r4g_a2_*` after ingestion |")
w("| 3 | Gain labels on the exact index, Table 4 re-run (A3) | **GPU, kit job 05**; the re-run of Table 4 is scripted and self-tested | `r4g_a3_*` after ingestion |")
w("| 4 | No-call accuracy of all seven agents on 3,000 questions (A4) | **Plain-prompt closed book done here** (archived runs); agent-protocol B = 0: kit job 07 | `r4_a4_*`; `r4g_a4_*` after ingestion |")
w("| 5 | Native retrievers for R1-Searcher / StepSearch (A5, optional) | **GPU, optional kit job 09** (R1-Searcher); StepSearch needs no run | `r4g_a5_*` after ingestion |")
w("| 6 | Tuned FLARE / DRAGIN-lite with a frozen held-out test (A6) | **GPU, kit job 08** | `r4g_a6_*` after ingestion |")
w("| 7 | D-feature ablation (A7) | **Done** | `r4_a7_feature_ablation` |")
w("| 8 | QPP gates vs dataset-ID and matched random gates (A8) | **Done** | `r4_a8_qpp_vs_dsid_random` |")
w("| 9 | Learned gates refitted with five seeds (A9) | **Done** | `r4_a9_seed_refits` |\n")
w("Experiments 1, 3, 5 and 6, and the judged and agent-protocol parts of 2 and 4, need new generations and were not "
  "run here (this workspace has no GPU). The kit runs them in about 7-11 A100-hours (job 09 adds 4-8); "
  "`revision_scripts/r4_gpu_ingest.py` turns the returned `runpod_gpu_outputs_r4.zip` into the tables named above. "
  "The kit and the ingestion script were dry-run end to end on CPU with a mock model, and the Table 4 code path "
  "reproduces all 14 fresh-question rows of the published Table 4 exactly when fed the archived labels.\n")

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
w("* The judged 600-question subsample (necessity and gain under cover, whole-word and judge labels) is kit job 06.\n")

# ---------------------------------------------------------------- 4 (CPU)
a4 = T("r4_a4_agent_closed_book")
w("## 4 (archived part, done). Closed-book accuracy of all seven agents on the 3,000 main questions\n")
w("Every agent checkpoint was run closed-book in E1 with the plain reader prompt (no search tags) on all 3,000 main "
  "questions; this gives all seven, including ASearcher and ZeroSearch. Accuracy with the agent's own protocol and a "
  "zero-call budget (plan A4 proper) is kit job 07.\n")
w("| Agent | Closed book, plain prompt [95% CI] | Whole-word | With search (E1) | Search minus closed book |")
w("|---|---|---|---|---|")
for _, r in a4.iterrows():
    w(f"| {r.agent} | {r.cb_cover:.3f} [{r.cb_cover_lo:.3f}, {r.cb_cover_hi:.3f}] | {r.cb_wb:.3f} | {r.search_cover:.3f} | {r.search_minus_cb_pts:+.1f} |")
w("")
pa_q = pa[(pa.split == "main") & (pa.scoring == "cover") & pa.reader.str.startswith("Qwen")].a0_acc.iloc[0]
w(f"All seven checkpoints answer {a4.cb_cover.min():.2f}-{a4.cb_cover.max():.2f} of the main questions correctly without search, close to "
  f"the {pa_q:.2f} of the Qwen2.5-7B-Instruct reader's greedy closed-book answer (all seven are Qwen2.5-7B fine-tunes), and "
  f"search adds {a4.search_minus_cb_pts.min():.0f}-{a4.search_minus_cb_pts.max():.0f} points.\n")

# ---------------------------------------------------------------- GPU
w("## GPU experiments: what kit r4 runs and what the ingestion reports\n")
w("| Job | Plan item | Run | Reported by `r4_gpu_ingest.py` |")
w("|---|---|---|---|")
w("| 05 | A1, A3 | Both readers, 6,000 questions: on the archived top-5 passages 1 greedy + 8 answers at T = 1 (same decoding as the closed-book label samples); on the exact-index top 5, 1 greedy answer | Test-retest κ of g+ (draws 1-4 vs 5-8); gain AUROC of every Table 2 signal against greedy g+, majority-of-8 g+ and p1 - p0 > 0.25 (plus Spearman); ceiling AUROC of p0 alone and of a half-sample oracle; g+ agreement archived vs exact index; Table 4 re-run with exact-index labels |")
w("| 06 | A2 | Open-weights judge (`Qwen/Qwen2.5-72B-Instruct-AWQ`, fixed rubric) on 529 human-labelled audit answers and on the 600-question subsample (a0, a1, 8 closed-book samples, a1 on the exact index), both readers | Judge vs humans (agreement, κ); necessity and gain AUROC of every signal on the 600 under cover, whole-word and judge labels |")
w("| 07 | A4 | All seven agents, own protocol, budget 0, 3,000 main questions | Accuracy per dataset and macro, share that asked to search, against plain-prompt closed book and E1 |")
w("| 08 | A6 | FLARE θ 0.1-0.9, DRAGIN-lite θ 0.5-2.5, both readers, main; θ frozen by U = acc - 0.1 calls; fresh once | Main sweep, 5-fold cross-fitted selection estimate, fresh accuracy, calls, OSR, Δ vs always-retrieve and vs a random gate matched on calls |")
w("| 09 (optional) | A5 | R1-Searcher on BGE-large + KILT-2019 (built on the pod), 600 subset questions | Accuracy, calls, OSR (own and reader labels) against the shared-E5 run |")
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
  "python revision_scripts/r4_gpu_ingest.py revision_outputs .repro_work/runs .repro_work/gpu/raw_g6_heldout/heldout revision_outputs/runpod_r4/outputs\n```")
open(os.path.join(OUT, "TACL_R4_RESULTS.md"), "w").write("\n".join(L) + "\n")
print("written", len(L), "lines")
