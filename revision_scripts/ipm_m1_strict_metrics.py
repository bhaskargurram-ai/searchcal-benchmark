#!/usr/bin/env python3
"""M1: stricter correctness metrics and the blind human-audit export.

1. Rescores every answer of the 25 leaderboard methods on the 3,000 main questions with cover match,
   word-boundary alias match, exact match (EM) and token F1, and re-derives
     - the leaderboard (Table 6): accuracy [95% CI], single/multi-hop, calls, OSR, USR, RH, tokens;
     - harm rates (Table 11): HR(theta) of each reader and RH(pi) of each policy under each binary metric;
     - rank stability of the leaderboard across metrics (Kendall tau).
2. Rescores the 3,000 fresh questions and re-derives the frozen-gate deltas of Table 9 under each metric
   (gate decisions are the frozen ones; only the correctness of the answers changes).
3. Writes the blind annotation workbook (tabs S1_Harmful_Flips, S2_Match_Disagreements, S3_Gold_Removed)
   from the 440 audited rows without any LLM-judge column, and the private key separately.

Necessity labels K/A/U stay as released (8 closed-book samples scored by cover match): the sample texts
were not saved, so the labels cannot be rescored. HR and RH under a stricter metric therefore use cover-match
K with stricter correctness of the final answer; a second variant conditions on a correct greedy
closed-book answer under the same metric.

usage: python ipm_m1_strict_metrics.py RUNS HELDOUT OUT_DIR
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import kendalltau

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ipm_common as C  # noqa: E402
import ipm_fresh as FR  # noqa: E402

RUNS, HELD, OUT = sys.argv[1:4]
TAB = os.path.join(OUT, "tables")
B = 10000
BIN = ["cover", "wb", "em"]
COL = {"cover": "cover", "wb": "wb", "em": "em_r", "f1": "f1_r"}
summary = {}

A, FE, LG = C.load_main_frames(OUT)
gold = C.gold_map(RUNS)
A = C.add_scores(A, gold)
assert (A.cover == A.acc).all() and (A.em_r == A.em).all(), "rescoring does not reproduce the released cover/EM"


def policy_rows(model, pol):
    g = A[(A.model == model) & (A.policy == pol)].sort_values(["dataset", "id"]).reset_index(drop=True)
    return g


def random_rows(model):
    """Exact expectation of a random gate at the per-dataset call rate of the mean-logprob gate (Table 6 row)."""
    cb, rag, ml = policy_rows(model, "closed_book"), policy_rows(model, "single_rag"), policy_rows(model, "gate:mean_logprob")
    assert (cb.id.values == rag.id.values).all() and (cb.id.values == ml.id.values).all()
    rate = ml.groupby("dataset").searched.mean()
    r = cb.dataset.map(rate).values
    g = cb.copy()
    g["policy"] = "random@mean_logprob"
    for m in COL.values():
        g[m] = r * rag[m].values + (1 - r) * cb[m].values
    g["calls"] = g["searched"] = r
    g["tokens"] = r * rag.tokens.values + (1 - r) * cb.tokens.values
    g["label"] = "?"            # rates are not defined for an expectation
    return g


def lb_row(g, block, model, pol, name, I):
    ds = g.dataset.values
    K, U = (g.label == "K").values, (g.label == "U").values
    s, ab = g.searched.values.astype(float), g.abstained.values.astype(float)
    row = {"block": block, "model": model, "policy": pol, "method": name}
    for m, c in COL.items():
        v = g[c].values
        row[f"acc_{m}"] = C.macro(v, ds)
        row[f"acc_{m}_lo"], row[f"acc_{m}_hi"] = C.q(C.boot_macro(v, ds, I))
        row[f"single_{m}"] = float(np.mean([v[ds == d].mean() for d in C.SINGLE]))
        row[f"multi_{m}"] = float(np.mean([v[ds == d].mean() for d in C.MULTI]))
        row[f"tokens_per_correct_{m}"] = float(np.mean([g.tokens.values[ds == d].sum() / max(v[ds == d].sum(), 1)
                                                         for d in C.DATASETS]))
        if m in BIN:
            row[f"rh_{m}"] = C.macro_cond((s == 1) & (v == 0) & K, K, ds) if K.any() else np.nan
    row["calls"] = C.macro(g.calls.values, ds)
    row["osr"] = C.macro_cond(s * K, K, ds) if K.any() else np.nan
    row["usr"] = C.macro_cond(((s == 0) & (ab == 0)) * U, U, ds) if U.any() else np.nan
    row["tokens_mean"] = C.macro(g.tokens.values, ds)
    return row


# ------------------------------------------------------------------ 1. leaderboard
rows = []
for model in C.READERS:
    for pol, name in C.READER_POLICIES.items():
        g = random_rows(model) if pol.startswith("random@") else policy_rows(model, pol)
        assert len(g) == 3000, (model, pol, len(g))
        I = C.boot_idx(g.dataset.values, B, seed=12345)
        rows.append(lb_row(g, C.READER_NAME[model], model, pol, name, I))
for ag, pol in C.AGENT_POLICY.items():
    g = policy_rows(ag, pol)
    assert len(g) == 3000, (ag, len(g))
    I = C.boot_idx(g.dataset.values, B, seed=12345)
    rows.append(lb_row(g, "Released agent (own checkpoint and labels)", ag, pol, C.AGENT_NAME[ag], I))
LB = pd.DataFrame(rows)
assert len(LB) == 2 * 17 + 8
# the released cover-match leaderboard is reproduced to floating-point precision
ref = pd.read_csv(os.path.join(OUT, "s3_main_metrics_with_ci.csv"))
for r in LB.itertuples():
    if r.policy in set(ref.policy) and r.model in set(ref.model):
        x = ref[(ref.model == r.model) & (ref.policy == r.policy)]
        if len(x):
            assert abs(x.acc.iloc[0] - r.acc_cover) < 1e-9 and abs(x.rh.iloc[0] - r.rh_cover) < 1e-9, (r.model, r.policy)
C.save_table(LB, TAB, "m1_leaderboard_by_metric")

# compact Table 6 view: accuracy under each metric with the drop from cover match
view = LB[["block", "method", "calls"] + [f"acc_{m}" for m in C.METRICS] + [f"rh_{m}" for m in BIN]].copy()
for m in ["wb", "em", "f1"]:
    view[f"drop_{m}_pts"] = 100 * (view[f"acc_{m}"] - view.acc_cover)
C.save_table(view, TAB, "m1_table6_leaderboard_strict_view")

# rank stability within each comparable block (reader policies + the agents shown with that reader in Table 6)
rk = []
for model, extra in [("qwen2.5-7b-it", list(C.AGENT_POLICY)[:7]), ("llama3.1-8b-it", ["selfrag-7b"])]:
    sub = LB[(LB.model == model) | (LB.model.isin(extra))]
    for m in ["wb", "em", "f1"]:
        t = kendalltau(sub.acc_cover, sub[f"acc_{m}"])
        r0 = sub.acc_cover.rank(ascending=False)
        r1 = sub[f"acc_{m}"].rank(ascending=False)
        mv = (r1 - r0)
        i = mv.abs().idxmax()
        rk.append({"block": C.READER_NAME[model], "metric": m, "n_methods": len(sub), "kendall_tau_vs_cover": t.statistic,
                   "p_value": t.pvalue, "max_rank_change": int(mv.abs().max()), "method_with_max_change": sub.method[i],
                   "top_method_cover": sub.method[sub.acc_cover.idxmax()], "top_method_metric": sub.method[sub[f"acc_{m}"].idxmax()]})
RK = pd.DataFrame(rk)
C.save_table(RK, TAB, "m1_rank_stability")

# ------------------------------------------------------------------ 2. harm rates by metric (Table 11)
hr = []
for model in C.READERS:
    rag = policy_rows(model, "single_rag")
    cb = policy_rows(model, "closed_book")
    lab = {}
    for ds in C.DATASETS:
        for r in C.jl(os.path.join(RUNS, "labels", model, ds + ".jsonl")):
            lab[r["id"]] = r
    a0txt = [lab[i]["cb_greedy"] for i in rag.id]
    g0 = C.rescore(a0txt, [gold[i] for i in rag.id])
    assert (g0["cover"] == rag.a0g.values).all(), "greedy closed-book rescoring does not reproduce cb_greedy_correct"
    ds = rag.dataset.values
    K = (rag.label == "K").values
    I = C.boot_idx(ds, B, seed=777)
    for m in BIN:
        a1 = rag[COL[m]].values
        a0 = g0[m]
        num = (K & (a1 == 0)).astype(float)
        den = K.astype(float)
        pt = C.macro_cond(num, den, ds)
        reps = np.array([C.macro_cond(num[i], den[i], ds[i]) for i in I[:2000]])
        Kc = K & (a0 == 1)
        num2 = (Kc & (a1 == 0)).astype(float)
        pt2 = C.macro_cond(num2, Kc.astype(float), ds)
        reps2 = np.array([C.macro_cond(num2[i], Kc[i].astype(float), ds[i]) for i in I[:2000]])
        hr.append({"quantity": "HR(theta)", "who": C.READER_NAME[model], "metric": m, "point": pt,
                   "ci_lo": C.q(reps)[0], "ci_hi": C.q(reps)[1], "point_given_greedy_cb_correct_same_metric": pt2,
                   "ci2_lo": C.q(reps2)[0], "ci2_hi": C.q(reps2)[1], "n_known": int(K.sum()), "n_known_cb_correct_metric": int(Kc.sum())})
for ag, pol in C.AGENT_POLICY.items():
    g = policy_rows(ag, pol)
    ds, K = g.dataset.values, (g.label == "K").values
    I = C.boot_idx(ds, B, seed=778)
    for m in BIN:
        num = ((g.searched.values == 1) & (g[COL[m]].values == 0) & K).astype(float)
        pt = C.macro_cond(num, K.astype(float), ds)
        reps = np.array([C.macro_cond(num[i], K[i].astype(float), ds[i]) for i in I[:2000]])
        hr.append({"quantity": "RH(pi)", "who": C.AGENT_NAME[ag], "metric": m, "point": pt, "ci_lo": C.q(reps)[0],
                   "ci_hi": C.q(reps)[1], "n_known": int(K.sum())})
HR = pd.DataFrame(hr)
C.save_table(HR, TAB, "m1_table11_harm_rates_by_metric")

# ------------------------------------------------------------------ 3. fresh questions (Table 9)
FEm = FR.load_main_features(os.path.join(OUT, "frames"))
fresh_rows, fresh_base = [], []
rng = np.random.default_rng(11)
for model in C.READERS:
    tr = FEm[FEm.model == model].reset_index(drop=True)
    te = FR.fresh_frame(HELD, model)
    ds = te.dataset.values
    I = C.boot_idx(ds, B, seed=11)
    for m in C.METRICS:
        fresh_base.append({"reader": C.READER_NAME[model], "metric": m, "closed_book": C.macro(te[f"cb_{m}"], ds),
                           "always_retrieve": C.macro(te[f"rag_{m}"], ds), "n_fresh": len(te)})
    for target, kind, pre in FR.GATES:
        oof, tau, s = FR.fit_frozen(tr, te, target, kind)
        r = s > tau
        rate = {d: r[ds == d].mean() for d in C.DATASETS}
        rd = np.array([rate[d] for d in ds])
        for m in C.METRICS:
            cbm, ragm = te[f"cb_{m}"].values, te[f"rag_{m}"].values
            acc = np.where(r, ragm, cbm)
            rnd = rd * ragm + (1 - rd) * cbm
            fresh_rows.append({
                "reader": C.READER_NAME[model], "gate": FR.GATE_NAME[(target, kind)], "pre_specified": pre, "metric": m,
                "tau": tau, "calls_cv_oof": float(np.mean([(oof > tau)[tr.dataset.values == d].mean() for d in C.DATASETS])),
                "calls_fresh": C.macro(r.astype(float), ds), "acc": C.macro(acc, ds),
                "acc_lo": C.q(C.boot_macro(acc, ds, I))[0], "acc_hi": C.q(C.boot_macro(acc, ds, I))[1],
                "d_vs_always_pts": 100 * C.macro(acc - ragm, ds),
                "d_vs_always_lo": 100 * C.q(C.boot_macro(acc - ragm, ds, I))[0], "d_vs_always_hi": 100 * C.q(C.boot_macro(acc - ragm, ds, I))[1],
                "random_matched_exact": C.macro(rnd, ds), "d_vs_random_pts": 100 * C.macro(acc - rnd, ds),
                "d_vs_random_lo": 100 * C.q(C.boot_macro(acc - rnd, ds, I))[0], "d_vs_random_hi": 100 * C.q(C.boot_macro(acc - rnd, ds, I))[1]})
FT = pd.DataFrame(fresh_rows)
# cover-match rows must reproduce the released Table 9 (g6_recomputed.json)
import json  # noqa: E402
g6 = json.load(open(os.path.join(OUT, "gpu_v6_check", "g6_recomputed.json")))["readers"]
key = {("g", "hgb"): "learned:g:hgb:D", ("g", "lr"): "learned:g:lr:D", ("n", "hgb"): "learned:n:hgb:D", ("n", "lr"): "learned:n:lr:D"}
for model in C.READERS:
    for (t, k), nm in FR.GATE_NAME.items():
        x = FT[(FT.reader == C.READER_NAME[model]) & (FT.gate == nm) & (FT.metric == "cover")].iloc[0]
        ref = g6[model][key[(t, k)]]
        assert abs(x.acc - ref["acc"]) < 1e-12 and abs(x.calls_fresh - ref["calls"]) < 1e-12, (model, nm)
C.save_table(FT, TAB, "m1_table9_fresh_gates_by_metric")
C.save_table(pd.DataFrame(fresh_base), TAB, "m1_fresh_fixed_policies_by_metric")

# ------------------------------------------------------------------ 4. blind annotation workbook + private key
from openpyxl import Workbook  # noqa: E402
from openpyxl.styles import Alignment, Font, PatternFill  # noqa: E402
from openpyxl.worksheet.datavalidation import DataValidation  # noqa: E402

AUD, JUD = os.path.join(OUT, "audits"), os.path.join(OUT, "audits_judged")
SHEETS = [("S1_Harmful_Flips", "audit_hr_flips_sample.csv", "audit_hr_flips_llm_judge.csv",
           {"label_class": ["T", "S", "C", "G", "U"]},
           "T: true harm (closed-book answer correct, searched answer wrong); S: searched answer also correct (alias, date or "
           "format the string match missed); C: closed-book answer not actually correct; G: gold or question problem; U: unsure."),
          ("S2_Match_Disagreements", "audit_match_disagreements_sample.csv", "audit_match_disagreements_llm_judge.csv",
           {"human_judgement_correct_YES_NO_UNSURE": ["YES", "NO", "UNSURE"],
            "failure_mode_substring_fp_alias_numeric_format_other": ["substring_fp", "alias", "numeric", "format", "other"]},
           "Is the answer correct for the question, given the gold aliases? If not, or if the metric was wrong, name the failure mode."),
          ("S3_Gold_Removed", "audit_e5_gold_removed_sample.csv", "audit_e5_gold_removed_llm_judge.csv",
           {"gold_or_paraphrase_still_in_passages_YES_NO": ["YES", "NO"]},
           "Gold passages were removed from the index. Does any retrieved passage still contain the gold answer or a paraphrase? "
           "If YES, give the passage id.")]
wb = Workbook()
ws0 = wb.active
ws0.title = "README"
intro = ["SEARCHCAL human annotation sheet (blind).",
         "This workbook holds 440 rows: 180 harmful flips (S1), 200 string-match disagreements (S2), 60 gold-removed answers (S3).",
         "It contains no label from any automated judge. Please do not consult the repository's audits_judged/ folder or any other "
         "judgement before finishing.",
         "Fill only the yellow columns. Use the drop-down values. Add free text in 'notes'.",
         "Return the file unchanged otherwise; rows are matched by audit_id."]
for i, t in enumerate(intro, 1):
    ws0.cell(i, 1, t)
key_rows = []
n_total = 0
yellow = PatternFill("solid", fgColor="FFF2CC")
for name, tmpl, judged, fill_cols, instr in SHEETS:
    T = pd.read_csv(os.path.join(AUD, tmpl), dtype=str).fillna("")
    J = pd.read_csv(os.path.join(JUD, judged), dtype=str).fillna("")
    assert (T.audit_id.values == J.audit_id.values).all()
    leak = [c for c in T.columns if c.lower().startswith("llm") or c.lower() == "judge" or "llm_judge" in c.lower()]
    assert not leak, leak
    for c in fill_cols:
        assert (T[c] == "").all(), f"{name}: {c} is not blank in the template"
    jc = [c for c in J.columns if c not in T.columns]
    for r in J.itertuples(index=False):
        d = r._asdict()
        key_rows.append({"sheet": name, "audit_id": d["audit_id"], **{c: d[c] for c in jc}})
    ws = wb.create_sheet(name)
    ws.cell(1, 1, instr).font = Font(italic=True)
    for j, c in enumerate(T.columns, 1):
        cell = ws.cell(2, j, c)
        cell.font = Font(bold=True)
        if c in fill_cols or c == "notes":
            cell.fill = yellow
    for i, row in enumerate(T.itertuples(index=False), 3):
        for j, v in enumerate(row, 1):
            ws.cell(i, j, v).alignment = Alignment(wrap_text=False, vertical="top")
    for c, opts in fill_cols.items():
        col = list(T.columns).index(c) + 1
        L = ws.cell(2, col).column_letter
        dv = DataValidation(type="list", formula1='"' + ",".join(opts) + '"', allow_blank=True)
        ws.add_data_validation(dv)
        dv.add(f"{L}3:{L}{len(T) + 2}")
        for i in range(3, len(T) + 3):
            ws.cell(i, col).fill = yellow
    ws.freeze_panes = "B3"
    n_total += len(T)
assert n_total == 440
xlsx = os.path.join(OUT, "SEARCHCAL_Human_Annotation_Sheet_FILLED_BLIND.xlsx")
wb.save(xlsx)
# verify: no judge text anywhere in the saved workbook
from openpyxl import load_workbook  # noqa: E402
chk = load_workbook(xlsx)
for ws in chk.worksheets:
    for row in ws.iter_rows(values_only=True):
        for v in row:
            assert not (isinstance(v, str) and ("llm_judge" in v or "Claude" in v or "Opus" in v)), (ws.title, v)
KEY = pd.DataFrame(key_rows)
KEY.to_csv(os.path.join(OUT, "audit_key_private.csv"), index=False)

# ------------------------------------------------------------------ summary
def pick(model, pol):
    return LB[(LB.model == model) & (LB.policy == pol)].iloc[0]


summary["leaderboard"] = {
    f"{C.READER_NAME.get(r.model, C.AGENT_NAME.get(r.model))} | {r.method}": {
        m: [round(getattr(r, f"acc_{m}"), 4), round(getattr(r, f"acc_{m}_lo"), 4), round(getattr(r, f"acc_{m}_hi"), 4)] for m in C.METRICS}
    for r in LB.itertuples()}
summary["rank_stability"] = RK.round(4).to_dict("records")
summary["harm_rates"] = HR.round(4).to_dict("records")
summary["fresh_gates"] = FT[["reader", "gate", "metric", "acc", "d_vs_always_pts", "d_vs_always_lo", "d_vs_always_hi",
                             "d_vs_random_pts", "d_vs_random_lo", "d_vs_random_hi", "calls_cv_oof", "calls_fresh"]].round(4).to_dict("records")
summary["fresh_fixed_policies"] = pd.DataFrame(fresh_base).round(4).to_dict("records")
summary["audit_workbook"] = {"rows": n_total, "tabs": [s[0] for s in SHEETS], "judge_columns_in_workbook": 0,
                             "private_key_rows": len(KEY)}
summary["notes"] = ["Cover-match rows reproduce s3_main_metrics_with_ci.csv and g6_recomputed.json exactly (asserted).",
                    "K/A/U labels are cover-match labels from 8 samples whose texts were not saved; they are not rescored.",
                    "Random gate row: exact expectation at the per-dataset call rate of the mean-logprob gate "
                    "(the paper's row is the mean of ten simulated seeds at the same rate)."]
C.jdump(summary, os.path.join(OUT, "m1_summary.json"))
print("M1 done:", len(LB), "leaderboard rows;", len(FT), "fresh rows; workbook rows", n_total)
print(view[["block", "method", "acc_cover", "acc_wb", "acc_em", "acc_f1"]].round(3).to_string())
print(RK.round(3).to_string())
