"""Recompute the two-annotator audit agreement from released files only.

Inputs (all tracked in git):
  revision_outputs/audits_human/SEARCHCAL_Annotation_Sheet_Human_Annotator_{A,B}.xlsx
  revision_outputs/audits_judged/*_llm_judge.csv          (the LLM-judge labels)
  revision_outputs/SEARCHCAL_Human_Annotation_Sheet_FILLED_BLIND.xlsx  (the blank blind sheet)
  revision_outputs/tables/human_audit_validation_summary.csv          (the author's summary)

Checks that both annotated sheets hold the same 440 rows and unchanged item cells as the
blind sheet, recomputes every agreement count and Cohen's kappa in the summary (CIs by a
percentile bootstrap, B = 2000, seed 0) and fails if a count or kappa differs.
Also reports how often the two annotators' free-text notes are word-for-word identical.

usage: python revision_scripts/ipm_human_audit_check.py [revision_outputs]
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score as kappa

OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "revision_outputs")
HUM = OUT / "audits_human"
SHEETS = {
    "S1_Harmful_Flips": ("label_class", "audit_hr_flips_llm_judge.csv", "llm_judge_class"),
    "S2_Match_Disagreements": ("human_judgement_correct_YES_NO_UNSURE",
                               "audit_match_disagreements_llm_judge.csv", "llm_judge_correct"),
    "S3_Gold_Removed": ("gold_or_paraphrase_still_in_passages_YES_NO",
                        "audit_e5_gold_removed_llm_judge.csv", "llm_judge_answer"),
}
FAIL = "failure_mode_substring_fp_alias_numeric_format_other"
rng = np.random.default_rng(0)


def sheet(path, name):
    return pd.read_excel(path, sheet_name=name, header=1).set_index("audit_id")


def clean(s):
    return s.fillna("").astype(str).str.strip()


def ci(x, y, b=2000):
    x, y = np.asarray(x), np.asarray(y)
    if (x == y).all():
        return 1.0, 1.0
    v = []
    for _ in range(b):
        i = rng.integers(0, len(x), len(x))
        if len(set(x[i]) | set(y[i])) > 1:
            v.append(kappa(x[i], y[i]))
    lo, hi = np.nanpercentile(v, [2.5, 97.5])
    return round(lo, 3), round(hi, 3)


def row(s, comp, x, y):
    k = 1.0 if (np.asarray(x) == np.asarray(y)).all() else kappa(x, y)
    lo, hi = ci(x, y)
    return dict(sample=s, n=len(x), comparison=comp, agree_n=int((np.asarray(x) == np.asarray(y)).sum()),
                kappa=round(k, 3), ci_lo=lo, ci_hi=hi)


rows, notes = [], []
blind = OUT / "SEARCHCAL_Human_Annotation_Sheet_FILLED_BLIND.xlsx"
for s, (col, jf, jc) in SHEETS.items():
    A = sheet(HUM / "SEARCHCAL_Annotation_Sheet_Human_Annotator_A.xlsx", s)
    B = sheet(HUM / "SEARCHCAL_Annotation_Sheet_Human_Annotator_B.xlsx", s)
    Z = sheet(blind, s)
    assert list(A.index) == list(B.index) == list(Z.index), f"{s}: rows differ from the blind sheet"
    items = [c for c in Z.columns if c != "notes" and c != col and c != FAIL and not c.startswith("passage_id")]
    for nm, X in (("A", A), ("B", B)):
        changed = int((X[items].astype(str) != Z[items].astype(str)).values.sum())
        assert changed == 0, f"{s}: annotator {nm} changed {changed} item cells"
        assert clean(X[col]).ne("").all(), f"{s}: annotator {nm} left labels blank"
    J = pd.read_csv(OUT / "audits_judged" / jf).set_index("audit_id").loc[A.index]
    a, b, l = clean(A[col]), clean(B[col]), clean(J[jc])
    if s == "S1_Harmful_Flips":
        m = a == b
        rows += [row(s, "Human A vs Human B (5-class)", a, b),
                 row(s, "Human A vs Human B (binary T)", a == "T", b == "T"),
                 row(s, "Human A vs LLM (5-class)", a, l), row(s, "Human B vs LLM (5-class)", b, l),
                 row(s, "Human A vs LLM (binary T)", a == "T", l == "T"),
                 row(s, "Human B vs LLM (binary T)", b == "T", l == "T"),
                 row(s, "Agreed Human (A==B) vs LLM (5-class)", a[m], l[m]),
                 row(s, "Agreed Human (A==B) vs LLM (binary T)", a[m] == "T", l[m] == "T")]
    elif s == "S2_Match_Disagreements":
        m = a == b
        rows += [row(s, "Human A vs Human B (YES/NO/UNSURE)", a, b),
                 row(s, "Human A vs Human B (failure_mode)", clean(A[FAIL]), clean(B[FAIL])),
                 row(s, "Human A vs LLM (YES/NO/UNSURE)", a, l), row(s, "Human B vs LLM (YES/NO/UNSURE)", b, l),
                 row(s, "Agreed Human (A==B) vs LLM (YES/NO/UNSURE)", a[m], l[m])]
    else:
        rows.append(row(s, "Human A vs Human B (gold in passages YES/NO)", a, b))
    norm = lambda t: " ".join(str(t).lower().strip().rstrip(".").split())
    for i in A.index:
        na, nb = A.at[i, "notes"], B.at[i, "notes"]
        if pd.notna(na) and pd.notna(nb):
            notes.append(dict(audit_id=i, words_A=len(str(na).split()), identical=norm(na) == norm(nb)))

R = pd.DataFrame(rows)
R.insert(4, "agree_pct", (R.agree_n / R.n).round(4))
ref = pd.read_csv(OUT / "tables" / "human_audit_validation_summary.csv")
M = ref.merge(R, on=["sample", "comparison"], suffixes=("_reported", "_recomputed"))
assert len(M) == len(ref) == len(R), "comparisons differ from the summary"
bad = M[(M.n_reported != M.n_recomputed) | (M.agree_n_reported != M.agree_n_recomputed)
        | ((M.kappa_reported - M.kappa_recomputed).abs() > 0.0005)]
M["ci_diff_max"] = np.maximum((M.ci_lo_reported - M.ci_lo_recomputed).abs(), (M.ci_hi_reported - M.ci_hi_recomputed).abs()).round(3)
cols = ["sample", "comparison", "n_reported", "agree_n_reported", "agree_n_recomputed",
        "kappa_reported", "kappa_recomputed", "ci_lo_recomputed", "ci_hi_recomputed", "ci_diff_max"]
(OUT / "tables").mkdir(exist_ok=True)
M[cols].to_csv(OUT / "tables" / "human_audit_validation_recomputed.csv", index=False)
N = pd.DataFrame(notes)
lng = N[N.words_A >= 8]
print(f"rows: {sum(len(sheet(HUM / 'SEARCHCAL_Annotation_Sheet_Human_Annotator_A.xlsx', s)) for s in SHEETS)}; "
      f"comparisons: {len(M)}; counts and kappas reproduced: {len(M) - len(bad)}/{len(M)}; "
      f"largest CI-end difference (bootstrap noise): {M.ci_diff_max.max():.3f}")
print(f"notes identical between A and B: {int(N.identical.sum())}/{len(N)} "
      f"({int(lng.identical.sum())}/{len(lng)} among notes of 8+ words)")
if len(bad):
    print(bad[cols].to_string())
    sys.exit(1)
