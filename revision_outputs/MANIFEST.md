# IP&M CPU revision bundle: manifest

All files are produced by `revision_scripts/ipm_cpu_revision.sh` from the released per-question runs (no GPU, no model call). 
Accuracy is cover match unless a file says otherwise; intervals are 95%. Section and table numbers refer to `manuscript/SEARCHCAL_manuscript_IPM_v4.docx` as in the repository.

| Comment | File (under revision_outputs/) | Updates | Content |
|---|---|---|---|
| M1 | `tables/m1_leaderboard_by_metric.*` | Table 6 (Section 6.1) | Accuracy [95% CI], single/multi, calls, OSR, USR, RH for the 25 methods under cover, word-boundary, EM and F1. |
| M1 | `tables/m1_table6_leaderboard_strict_view.*` | Table 6; Supplement S3 | Compact view: accuracy per metric and drop from cover match. |
| M1 | `tables/m1_rank_stability.*` | Section 6.1 text; Section 6.8 | Kendall tau of the leaderboard under each metric against cover match. |
| M1 | `tables/m1_table11_harm_rates_by_metric.*` | Table 11 (Section 6.5) | HR(theta) and RH(pi) under cover, word-boundary and EM. |
| M1 | `tables/m1_table9_fresh_gates_by_metric.*` | Table 9 (Section 6.3) | Frozen gates on fresh questions under each metric. |
| M1 | `tables/m1_fresh_fixed_policies_by_metric.*` | Section 6.3 text | Closed book and always-retrieve on fresh questions per metric. |
| M1 | `SEARCHCAL_Human_Annotation_Sheet_FILLED_BLIND.xlsx` | Section 6.8; Tables 15-16 | Blind workbook, 440 rows (S1 180, S2 200, S3 60), no judge column. |
| M1 | `audit_key_private.csv` | Section 6.8 | LLM-judge labels keyed by audit_id. Private: not in the workbook, not in git (same labels as audits_judged/). |
| M1 | `audits_human/SEARCHCAL_Annotation_Sheet_Human_Annotator_{A,B}.xlsx` | Section 6.8; Tables 15-16 | The two human annotators' labels for all 440 rows, in the blind workbook's layout. |
| M1 | `audits_human/human_annotators_A_vs_B.csv` | Section 6.8 | Row-by-row comparison of the two annotators (label, agreement, notes). |
| M1 | `tables/human_audit_validation_summary.csv` | Section 6.8 | Agreement counts and Cohen's kappa: A vs B, each annotator vs the LLM judge. |
| M1 | `tables/human_audit_validation_recomputed.csv` | Section 6.8 | The same counts and kappas recomputed by ipm_human_audit_check.py from released files. |
| M2 | `tables/m2_operating_points_e4_questions.*` | Table 14 (Section 6.7); new supplement table | Calls and accuracy of each operating point on the 1,500 E4 questions. |
| M2 | `tables/m2_cap_matched_agents_vs_baselines.*` | Sections 6.5 and 6.7; Table 14 | Agents minus IRCoT / prompted agent at the same hard cap. |
| M2 | `tables/m2_call_matched_agents_vs_baselines.*` | Sections 6.1 and 6.5 | Agents against baselines at matched mean calls (concave envelope of operating points). |
| M3 | `tables/m3_in_domain_vs_ood.*` | Sections 5.5 and 6.5 | Accuracy on NQ+HotpotQA vs the other four datasets, and the gap relative to always-retrieve. |
| M3 | `tables/m3_agent_K_under_reader_prompt.*` | Table 6 notes; Section 6.5 | Agent OSR/USR/RH with K from the agent (reader prompt) and from the Qwen reader. |
| M3 | `tables/m3_osr_vs_hiprag_definition.*, tables/m3_osr_definitions.*` | Section 3.2 (Definition 5); Section 6.5 | Our OSR against HiPRAG's step-level definition. |
| M4 | `tables/m4_utility_grid_lambda_mu.*` | Section 6.1; new supplement table | U = Acc - lambda calls - mu confident error for every method, 5 x 5 grid. |
| M4 | `tables/m4_best_non_oracle_policy_per_cell.*` | Section 6.1 text | Best realisable policy per (lambda, mu). |
| M4 | `tables/m4_token_cost.*` | Table 6 (new column); Supplement S3 | Mean tokens and tokens per correct answer. |
| M4 | `figures/m4_utility_grid_best_policy.png` | New figure (Section 6.1 or supplement) | Best policy and its utility over always-retrieve per (lambda, mu). |
| M5 | `tables/m5_remark1_waterfall.*` | Section 3.2 (Remark 1); Supplement S5 | Exact decomposition for closed book, always-retrieve, two learned gates, oracle. |
| M5 | `figures/m5_remark1_waterfall.png` | New figure (Section 3.2 or 6.4) | Waterfall of the Remark 1 terms, both readers. |
| M6 | `tables/m6_auroc_F_vs_H_within_U.*` | Table 7 (Section 6.2) | AUROC of F vs H within U for the 7 raw signals and the learned gates. |
| M6 | `tables/m6_gplus_reliability_ceiling.*` | Section 6.2 text; Section 6.4 | Reliability and AUROC ceilings of g+ under sampling noise. |
| M6 | `tables/m6_label_split_half_reliability.*` | Section 3.2 (Definition 3); Section 8 (Limitations) | Split-half agreement of the K/A/U and necessity labels. |
| M6 | `m6_summary.json (disjointness)` | Section 6.2; Table 7 note | Labels and self-consistency share all 8 samples; disjoint re-evaluation pending (GPU). |
| M7 | `tables/m7_table9_fresh_controls_and_intervals.*` | Table 9 (Section 6.3) | Dataset-ID-only gates, rate-targeting thresholds, question / cluster / full-pipeline intervals. |
| M7 | `tables/m7_fresh_fixed_policies.*` | Section 6.3 text | Closed book and always-retrieve on fresh questions. |
| M8 | `tables/m8_holm_harmonised_families.*` | Section 6.2; Table 8; Table 9 | Confirmatory (4) and exploratory (42) Holm families with original and harmonised p. |
| M8 | `tables/m8_cluster_bootstrap_main_contrasts.*` | Tables 6 and 8 | Dataset-cluster bootstrap intervals for accuracy contrasts. |
| M12 | `reference_audit.csv` | References | Resolution and metadata check of every reference. |
| M12 | `tables/m12_docx_number_check.*` | Tables 6, 8, 9, 11 | Every printed number compared with the recomputed value. |
| all | `cpu_revision_summary.json` | all | Key numbers, intervals, p-values and differences from every module. |

## Read before using

* `audit_key_private.csv` holds the LLM-judge labels; the human annotation is complete and the same labels are public in `revision_outputs/audits_judged/`. `ipm_human_audit_check.py` recomputes the agreement table from released files.
* K/A/U labels are cover-match labels from 8 closed-book samples whose texts were not saved. They are not rescored under stricter metrics, and the self-consistency signal shares all 8 samples with them; the disjoint re-evaluation needs new samples (GPU).
* The full-pipeline bootstrap of Table 9 used B = 400 resamples (refit inside each); the script's default is 1,000.
* Table 9 prints the nested-CV call rate of Table 8 as "CV"; the frozen gate is a separate fit whose own out-of-fold call rate is in `m7_table9_fresh_controls_and_intervals` (`calls_cv`).
* The dataset-ID-only gates search all or none of a dataset, so their difference from a random gate matched per dataset is zero by construction: the learned gates' lead over that random gate comes from ranking questions within a dataset.
* `m12_docx_number_check` lists every printed number that differs from the recomputed value.
