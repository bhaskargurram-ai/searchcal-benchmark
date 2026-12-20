# Pending GPU and human tasks (SEARCHCAL, v6 revision, 18 December 2026)

Revision environment: 2 CPU cores, 15 GB RAM, **no GPU**. The CPU analyses are computed here from the released
per-question run files. The GPU tasks G1, G3, G4, G5 and G6 were **run by the author** on 18 December 2026 on RunPod
(A100 SXM, L40S, RTX 6000 Ada); their results were supplied as `revision_outputs/gpu_v5/SEARCHCAL_v5_GPU_results.md` and imported by
`revision_scripts/import_gpu_results.py`, which checks each table for internal consistency
(`revision_outputs/gpu_v5/import_checks.json`). The author then supplied all three raw archives
(`raw_g1_e5_abst2x2.tgz`, `raw_g6_heldout.tgz`, `raw_e6_labels.tgz`, now in `revision_outputs/gpu_v5/raw/`);
`revision_scripts/recompute_gpu_from_raw.py` recomputes G1, G3, G4, G5 and G6 from them: 474 of 476 imported values
agree within rounding, the other two being G4 bootstrap interval ends that differ by 0.01
(`revision_outputs/gpu_v6_check/recomputed_vs_imported.csv`). GPU-hours were not recorded.

**Correctness audit (LLM judge, then two blind human annotators; 20 December 2026).** The 180 harmful-flip, 200
match-disagreement and 60 gold-removed rows were labelled first by one LLM judge, Claude Opus 5.5
(`revision_outputs/audits_judged/`), and then by two human annotators in copies of the blind workbook
(`revision_outputs/audits_human/`). Between the annotators: kappa 0.914 (S1), 0.960 (S2), 1.000 (S3); each
annotator with the judge: 0.73-0.75 (S1) and 0.83-0.84 (S2). Recomputed by `revision_scripts/ipm_human_audit_check.py`.

## GPU tasks — bundle `gpu_bundle/` (README, `run_all.sh`, Colab notebook)

| ID | Task | Status | Where in v6 |
|---|---|---|---|
| G1 | Balanced 2×2 abstention study (instruction × policy) | **Done** (54/54 runs) | §9.6, Table 19 |
| G2 | Native-retriever check for R1-Searcher and ReSearch | **Not run** (optional) | stated in §9 and Limitations |
| G3 | Label stability, m = 16 at T = 0.7 and 1.0 | **Done** | §9 Labels, Table 29 (App. C) |
| G4 | E6 rerun keeping per-request records | **Done** | App. D, Table 36 |
| G5 | Agent relabel in each agent's own trained format | **Done** | §9.3, Table 30 (App. C) |
| G6 | One-time held-out test of the pre-specified learned gate on 3,000 fresh questions per reader | **Done** (question-draw bug fixed before the run; fix now in the bundle) | §9.2, Table 11 |
| G7 | Efficiency- or abstention-aware agent (AdaSearch, Search-P1, GRACE, AWA-RL) if a checkpoint is released | **Not run** (optional) | — |
| G8 | Raw GPU outputs in the repository | **Done**: all three archives added; G1 and G3–G6 recomputed from them | `revision_outputs/gpu_v5/raw/` |

## Human or author tasks

| ID | Task | Review item | Where |
|---|---|---|---|
| H1–H3 | Human validation of the 440 LLM-judge audit labels | Major 1 | **Done** (two annotators, all 440 rows): `revision_outputs/audits_human/` |
| H3b | Gold-removed passage check: does a paraphrase or duplicate of the gold survive in the retrieved passages? | Major 2 | **Done** (S3 of the human audit: 7 of 60 YES, both annotators) |
| H4 | Human review of the 1,785 records excluded by the automation tool alone, or of a stratified sample of them (the author retained 11 of 98 checked) | PRISMA | `survey/data/screen/derived/screening_status.csv` (status `excluded_by_automation_no_human_review`) |
| H5 | Full-text assessment of the 519 new candidates retained at title and abstract (amendments A5, A10) | PRISMA | `survey/data/screen/derived/screening_status.csv` |
| H5b | A second human screener on the blind sample, for inter-human agreement | PRISMA | `survey/data/screen/blind_sample_v2.csv` |
| H6 | Second coder for taxonomy codes; risk-of-bias appraisal | PRISMA | — |
| H7 | Licensing decision for OverSearchQA-derived records (CC BY-NC-ND 4.0) | Minor 7 | `DATA_LICENSE.md` |
| H8 | Publish the GitHub release `v1.0.0-ipm` after enabling the repository in Zenodo (zenodo.org → GitHub → switch on `searchcal-benchmark`); Zenodo then mints the DOI (metadata in `.zenodo.json`). Add the DOI to the Data availability statement and to App. B.5 | Minor 7 | GitHub → Releases; zenodo.org |
| H9 | Report how many LLM pre-filled taxonomy cells were changed — the pre-fill snapshot is not in the repository | Minor 6 | author's own records |
| H10 | Identify the "Dong & Wang" paper named by the review (not found on arXiv or the web) and add it to Table 4 | Major 6 | — |
| H11 | Check the Kim (2607.05752) row of Table 4 against the full text (fetch was rate-limited; row is abstract-only) | Major 6 | — |
| H12 | State the target venue's AI-use policy and which revision steps you re-ran yourself | Minor 8 | §11 statement |
