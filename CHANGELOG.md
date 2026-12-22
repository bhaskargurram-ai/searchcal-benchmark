# Changelog

## Unreleased (21 December 2026)

- TACL revision, Round 4: CPU experiments (`revision_scripts/r4_cpu_tacl.py`, tables `r4_*`), results document
  `revision_outputs/TACL_R4_RESULTS.md`, GPU kit r4 (jobs 05-09 in `runpod_gpu_kit/`, data in `runpod_gpu_kit/data/r4/`),
  ingestion script `revision_scripts/r4_gpu_ingest.py`, blind annotation sheet for 200 judged questions.
- TACL Round 4 GPU results (`revision_outputs/runpod_r4/`, tables `r4g_*`): repeated retrieval answers, exact-index
  gain labels and Table 4, judge validation and judged subsample, agents with no call allowed, FLARE / DRAGIN-lite
  sweep with a selection-rule check (`revision_scripts/r4_sweep_followup.py`); results document updated.

## v1.0.2-ipm (21 December 2026)

- Manuscript revision 5 (`manuscript/SEARCHCAL_manuscript_IPM_v5.docx`, and a tracked-changes copy against
  revision 4), built by `revision_scripts/build_manuscript_v5.py`: new Section 6.9 (GPU follow-up) with Tables 17
  (retrieval-score gates), 18 (agent controls) and 19 (latency); two rows added to Table 5; within-dataset gain AUROC
  and disjoint self-consistency in 6.2; threshold stability in 6.3; question-level retriever response in 6.7;
  abstract, 2.4, 5.5, 7.1, 7.4, Limitations, Conclusion and data availability updated; Zhou and Croft (2007) added.
- IP&M Round 3 GPU results (`revision_outputs/runpod_r3/`, `revision_outputs/tables/r3g_*`).
- Manuscript v5 cleanup: Zenodo DOI 10.5281/zenodo.25456469 and date (20 December 2026); reporting checklist
  renumbered Table 20; training stacks of Search-R1, ReSearch and StepSearch stated (Sections 5.5 and 8); automated
  judge described without a product name and a shorter AI-use declaration; all tables fitted to the page width;
  Figures 2, 3, 6 and 8 replaced by the refreshed 300-dpi images, with captions matched to them; bold run-in label
  of the first open problem in 7.4 fixed.

## v1.0.1-ipm (20 December 2026)

Archival re-release of v1.0.0-ipm for Zenodo DOI minting: the content is unchanged.
`.zenodo.json` uses Zenodo's licence id (`mit`); version fields set to 1.0.1-ipm.

## v1.0.0-ipm, final (20 December 2026)

- Manuscript replaced by revision 4 (`manuscript/SEARCHCAL_manuscript_IPM_v4.docx`); cover letter and highlights
  added (`manuscript/IPM_Cover_Letter_and_Highlights.docx`).
- Correctness audit: the two human annotators' sheets for all 440 rows (`revision_outputs/audits_human/`), the
  agreement summary (`revision_outputs/tables/human_audit_validation_summary.csv`) and a script that recomputes
  it from released files (`revision_scripts/ipm_human_audit_check.py`). README, PROTOCOL (section 14), the
  pending-task list and the LaTeX audit text no longer say that no human annotated the audit.
- CPU analyses for IP&M Major Comments M1-M8 and M12 (`revision_scripts/ipm_*`, outputs in `revision_outputs/`).

## v1.0.0-ipm (19 December 2026)

First release of this repository, accompanying the manuscript submitted to
*Information Processing & Management*. It starts a clean history; earlier development took
place in a separate repository whose history is not carried over.

Changes against the last development state:

- **Literature screening.** Screener roles are stated as executed: Screener 1 is an automation
  tool (Qwen2.5-32B-Instruct-AWQ) and Screener 2 is the author, the only human screener. The
  human records are `survey/data/screen/human_screener_2.csv`. There is no separate human export
  for a Screener 1 pass, so the pass is recorded as single-human and unverified
  (`survey/protocol/PROTOCOL.md`). The automation tool's raw output is quarantined in
  `archive/llm_screening_raw/` with a provenance note and is never relabelled as human screening.
- **Third screener removed** (PROTOCOL.md, A10): its columns, the 2-of-3 consensus rule, the
  majority and single-screener tiers, the 1,087-record update search and the LLM full-text check
  whose input it chose. The full-text check output is kept in `archive/llm_fulltext_check/`.
- **Counts recomputed** by `survey/tools/screening_summary.py` from the remaining records:
  4,973 identified; 1,837 duplicates; 3,136 screened (1,329 by the human); 2,460 excluded,
  1,785 of them by the automation tool without human review; 676 retained; 519 new candidates
  pending full-text assessment; 179 coded papers. Human vs automation-tool agreement on the blind
  sample: binary kappa 0.43 (95% CI 0.33-0.52), three-class 0.34 (0.26-0.42), n = 607.
  No inter-human agreement exists.
- `revision_scripts/phase1_audit.py`, `make_figures_v4.py`, `verify_claims.py` and `reproduce.sh`
  follow the new screening records; the flow diagram is drawn by `screening_summary.py`.
- Manuscript (`manuscript/SEARCHCAL_manuscript_IPM.docx` and `survey/paper/`): Section 4,
  Limitations, data availability and AI declaration updated; new repository URL; a withdrawn
  preprint (arXiv 2603.07379) no longer cited; DOI added for Natural Questions.
- `CITATION.cff`, `.zenodo.json` and `DATA_LICENSE.md` updated; OverSearchQA-derived files named.
