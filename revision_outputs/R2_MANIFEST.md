# IP&M Round 2 CPU analyses: manifest

Produced by `revision_scripts/r2_cpu_round2.sh` from the released per-question runs (no GPU, no model call). Accuracy is cover match unless a file says otherwise; intervals are 95%. Section, table and figure numbers refer to `manuscript/SEARCHCAL_manuscript_IPM_v4.docx`.

| Comment | File (under revision_outputs/) | Updates | Content |
|---|---|---|---|
| M3 | `tables/r2_m3_qpp_and_rule_baselines.*` | Sections 6.2-6.3; new supplement table | Passage-ID QPP proxy, retrieve-iff-multi-hop rule, PopQA popularity gate (PopQA only) with references; main (cross-fitted) and fresh (frozen), both readers: necessity, gain and F-vs-H AUROC, accuracy [95% CI], calls, differences from always-retrieve and matched random gates. |
| M3 | `tables/r2_m3_feature_availability.*` | Section 6.2 text | Which retrieval-side features the saved runs contain (no retrieval scores; passage IDs; PopQA s_pop). |
| M4 | `tables/r2_m4_per_dataset_gates.*` | Table 9; new supplement table | Per dataset: accuracy [95% CI], calls, difference from always-retrieve [95% CI] for closed book, always, 4 learned gates, mean-logprob gate, 2 dataset-ID gates; main and fresh; cover and wb; both readers. |
| M4 | `tables/r2_m4_per_dataset_summary.*` | Section 6.3 text | Per dataset and reader: how many gates beat or lose to always-retrieve (CI), best difference; high (TriviaQA) vs low (PopQA, MuSiQue) closed-book datasets. |
| M2 | `tables/r2_m2_gain_noise_simulation.*` | Section 6.4 (g+ ceiling) | AUROC of each signal against g+ with audited cover-match errors corrected in a0 and/or a1 (500 draws), against the observed labels. |
| M2 | `tables/r2_m2_gain_noise_summary.*` | Section 6.4 text | Mean and largest AUROC change per scenario and reader. |
| M11 | `tables/r2_m11_per_question_degradation.*` | Figure 9; Section 6.7 | Per-question paired call change under BM25, BM25+E5 rerank, E5-degraded vs E5 [95% CI]; shares up/down/same; accuracy change; Spearman of accuracy drop vs call change. |
| M13 | `tables/r2_mcnemar_and_paired_boot.*` | Tables 8 and 9 | t-test, paired bootstrap and exact McNemar p for each gate vs always-retrieve and vs random (McNemar over 1,000 random realisations). |
| Minor | `tables/r2_compute_summary.*` | Compute statement | Logged prompt/generated tokens, records and retrieval calls per experiment and model; no timestamps exist. |
| Q8 | `tables/r2_baseline_hyperparams.*` | Section 5 / supplement | FLARE and DRAGIN-lite thresholds, triggers, queries, k, caps and decoding, with the source line. |
| M1 | `tables/r2_m1_wb_vs_cover_diffs.*` | Tables 6, 9, 11 | Each quantity under cover and whole-word match, its change, rank change and whether a conclusion changes. |
| Pres. | `tables/r2_fig8_abstention_points.*` | Figure 8 | Abstention rates, unanswerable share of answered and coverage, with and without the instruction (from raw G1 runs). |
| Pres. | `figures/r2_refreshed/fig2_accuracy_vs_calls.{png,pdf}` | Figure 2 | Okabe-Ito palette; gain (diamond) vs necessity (square) gates; legend below the panels. |
| Pres. | `figures/r2_refreshed/fig3_signal_discrimination_calibration.{png,pdf}` | Figure 3 | AUROC for necessity and gain; reliability with ECE; shared legend below. |
| Pres. | `figures/r2_refreshed/fig6_over_under_search_and_harm.{png,pdf}` | Figure 6 | Reader-based methods and released agents in separate panels (a-b, c-d). |
| Pres. | `figures/r2_refreshed/fig8_abstention.{png,pdf}` | Figure 8 | Without (open) and with (filled) instruction; labels clear of arrows; legend below panel a. |

## Read before using

* Score-based QPP (top-1 score, margin, NQC) cannot be computed from the saved runs; a passage-ID proxy is reported as exploratory.
* The degraded retriever replaces each top-k slot with probability 0.5 by an E5 passage from ranks 20-50 (topical distractors), not a random passage.
* DRAGIN-lite's code uses the maximum token entropy without the position weight that its docstring mentions.
* No run record holds a timestamp; GPU-hours were not recorded and are not reported.
* K/A/U labels stay cover-match labels in every metric view.
* The QPP proxy needs the retrieval step (not the reading call) before deciding; its call count is reading calls.
* M4 main decisions are cross-validated; fresh decisions come from gates fitted once on all main questions. The fresh mean-logprob gate uses a threshold chosen on all main questions by the same lambda = 0.1 rule.
* M2 reader audit rates rest on 51 (cover-1/EM-0) and 16 (cover-0/EM-0) human-consensus rows; the pooled rate rests on 132.
* Figure 8 numbers are recomputed from the raw G1 runs and checked against `gpu_v6_check/g1_recomputed.csv`.
