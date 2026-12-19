"""Phase 1 ground-truth audit. Writes revision_outputs/audit/phase1_audit.json.
Usage: phase1_audit.py RUNS_DIR REPO_SURVEY_DIR OUT_JSON"""
import sys, json, glob, collections
import pandas as pd
RUNS, SURV, OUT = sys.argv[1:4]
A = {}
# 1. label protocol as executed
recs = [json.loads(l) for f in glob.glob(f"{RUNS}/labels/*/*.jsonl") for l in open(f)]
mism = sum(1 for r in recs if r['label'] != ('known' if r['n_correct'] >= 6 else 'unknown' if r['n_correct'] <= 2 else 'uncertain'))
A['label_protocol'] = {
  'source': 'src/wts/labels.py necessity_labels(n=8, temperature=1.0, hi=6, lo=2, metric=cover) + configs/e1_main.yaml labels:{n:8,temperature:1.0}',
  'n_label_records': len(recs), 'n_values': dict(collections.Counter(r['n'] for r in recs)),
  'label_counts': dict(collections.Counter(r['label'] for r in recs)), 'mismatches_vs_rule': mism,
  'K_rule': 'n_correct>=6 of 8', 'unknown_rule': 'n_correct<=2 of 8', 'ambiguous_rule': '3..5 of 8 -> label uncertain; excluded from OSR and USR denominators',
  'a1_definition': 'greedy single-call RAG (single_rag, E5 top-5) cover-match correctness; one decode, not sampled',
  'oracle_gate': 'skip retrieval iff greedy closed-book answer is correct (cb_greedy_correct) -- uses privileged a0',
  'v3_def3_text': 'm=5, T=0.7, +1 greedy, >=1/2 -- NOT what was executed',
  'v3_HR_column': 'harm_rate = P[final wrong | cb_greedy_correct AND searched] (src/wts/metrics.py) -- neither HR(theta) nor RH(pi) as defined in v3'}
# 2. PRISMA flow, recomputed from the released screening records
#    (human screener 2 + automation tool screener 1; no third screener, no update search)
s = json.load(open(f"{SURV}/data/screen/derived/screening_summary.json"))
st = s['status']
pr = {
 'identified_sources': s['identified'], 'identified_total': s['identified_total'],
 'duplicates_removed': s['duplicates_removed_automatic'] + s['duplicates_removed_audit'],
 'records_screened': s['records_screened'], 'screened_by_human_total': s['screened_by_human_total'],
 'excluded_by_automation_no_human_review': st['excluded_by_automation_no_human_review'],
 'excluded_by_human': s['excluded_by_human'], 'excluded_out_of_date_range': s['excluded_out_of_date_range'],
 'retained_total': s['retained_total'], 'retained_by_human': s['retained_by_human'],
 'retained_new_candidates_fulltext_pending': s['retained_new_candidates'],
 'coded_corpus': s['corpus_size'], 'corpus_excluded_by_both_on_abstract': s['corpus_excluded_by_both'],
 'kappa_blind_sample': {k: s['kappa_blind_sample'][k] for k in ('n', 'kappa_binary', 'kappa_binary_ci95', 'kappa_3class', 'kappa_3class_ci95')},
 'kappa_raters': s['kappa_blind_sample_raters'],
 'pending': ['full-text assessment of the new candidate records',
             'inter-human agreement (one human screener)',
             're-screening under amendment A4'],
}
pr['checks'] = {
 'identified - duplicates == screened': pr['identified_total'] - pr['duplicates_removed'] == pr['records_screened'],
 'excluded + retained == screened': s['excluded_total'] + s['retained_total'] == s['records_screened'],
 'excluded split adds up': pr['excluded_by_human'] + pr['excluded_by_automation_no_human_review'] + pr['excluded_out_of_date_range'] == s['excluded_total'],
 'retained split adds up': pr['retained_by_human'] + st['retained_auto_only'] == s['retained_total'],
}
A['prisma'] = pr
A['licences'] = {
 'When2Call': {'licence': 'CC BY 4.0', 'source': 'huggingface.co/datasets/nvidia/When2Call dataset card (license field cc-by-4.0)', 'checked': '2026-12-18 via web fetch'},
 'BFCL (v4 irrelevance)': {'licence': 'Apache-2.0 (repository licence; no separate data licence found on repository front page)', 'source': 'github.com/ShishirPatil/gorilla', 'checked': '2026-12-18 via web fetch'},
 'OverSearchQA': {'licence': 'CC BY-NC-ND 4.0', 'source': 'github.com/apple/ml-over-searching/blob/main/LICENSE.md (fetched 17 Dec 2026 after two rate-limited attempts)', 'note': "NonCommercial and NoDerivatives: released E5 records derived from OverSearchQA should not be placed under the repository's CC BY 4.0 data licence; the paper flags this for the author (H7)."}}
json.dump(A, open(OUT, 'w'), indent=1)
print(json.dumps(pr['checks'])); print('label mismatches', mism)
