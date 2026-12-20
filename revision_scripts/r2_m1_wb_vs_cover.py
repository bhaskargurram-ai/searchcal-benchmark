#!/usr/bin/env python3
"""R2-M1: whole-word (wb) match as the primary view, against cover match (CPU only).

Reads the M1 tables (ipm_m1_strict_metrics.py) and lists, for Tables 6, 9 and 11, every quantity under both
metrics with its change: Table 6 accuracy and rank of each of the 42 method rows within its reader block;
Table 9 the frozen gates' accuracy, difference from always-retrieve and from random, with whether the sign or the
95% CI's relation to zero changes; Table 11 HR(theta) and RH(pi). Writes one long table and prints a summary.

usage: python r2_m1_wb_vs_cover.py OUT_DIR
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ipm_common as C  # noqa: E402

OUT = sys.argv[1]
TAB = os.path.join(OUT, "tables")
rd = lambda n: pd.read_csv(os.path.join(TAB, n + ".csv"))
rows = []

L = rd("m1_leaderboard_by_metric")
for blk, g in L.groupby("block"):
    g = g.copy()
    g["rank_cover"] = g.acc_cover.rank(ascending=False, method="min")
    g["rank_wb"] = g.acc_wb.rank(ascending=False, method="min")
    for r in g.itertuples():
        rows.append({"table": "Table 6", "block": blk, "item": r.method, "quantity": "accuracy", "cover": r.acc_cover,
                     "wb": r.acc_wb, "change": r.acc_wb - r.acc_cover, "rank_cover": r.rank_cover, "rank_wb": r.rank_wb,
                     "rank_change": r.rank_cover - r.rank_wb, "ci_excludes_0_cover": np.nan, "ci_excludes_0_wb": np.nan,
                     "conclusion_changes": abs(r.rank_cover - r.rank_wb) > 0})

T9 = rd("m1_table9_fresh_gates_by_metric")
for (rdr, gate), g in T9.groupby(["reader", "gate"]):
    c, w = g[g.metric == "cover"].iloc[0], g[g.metric == "wb"].iloc[0]
    for q, lo, hi in [("acc", "acc_lo", "acc_hi"), ("d_vs_always_pts", "d_vs_always_lo", "d_vs_always_hi"),
                      ("d_vs_random_pts", "d_vs_random_lo", "d_vs_random_hi")]:
        ec = (c[lo] > 0) or (c[hi] < 0)
        ew = (w[lo] > 0) or (w[hi] < 0)
        rows.append({"table": "Table 9", "block": rdr, "item": gate, "quantity": q, "cover": c[q], "wb": w[q],
                     "change": w[q] - c[q], "rank_cover": np.nan, "rank_wb": np.nan, "rank_change": np.nan,
                     "ci_excludes_0_cover": ec if q != "acc" else np.nan, "ci_excludes_0_wb": ew if q != "acc" else np.nan,
                     "conclusion_changes": (q != "acc") and (ec != ew or np.sign(c[q]) != np.sign(w[q]))})

H = rd("m1_table11_harm_rates_by_metric")
for (qty, who), g in H.groupby(["quantity", "who"]):
    if not {"cover", "wb"} <= set(g.metric):
        continue
    c, w = g[g.metric == "cover"].iloc[0], g[g.metric == "wb"].iloc[0]
    rows.append({"table": "Table 11", "block": qty, "item": who, "quantity": qty, "cover": c.point, "wb": w.point,
                 "change": w.point - c.point, "rank_cover": np.nan, "rank_wb": np.nan, "rank_change": np.nan,
                 "ci_excludes_0_cover": np.nan, "ci_excludes_0_wb": np.nan,
                 "conclusion_changes": not (w.ci_lo <= c.point <= w.ci_hi)})
D = pd.DataFrame(rows)
C.save_table(D, TAB, "r2_m1_wb_vs_cover_diffs")
RS = rd("m1_rank_stability")
S = {"table6_kendall_tau_wb": RS[RS.metric == "wb"][["block", "kendall_tau_vs_cover", "max_rank_change"]].to_dict("records"),
     "table6_accuracy_change_range_pts": [100 * D[D.table == "Table 6"].change.min(), 100 * D[D.table == "Table 6"].change.max()],
     "table6_rows_changing_rank": int((D[D.table == "Table 6"].rank_change != 0).sum()),
     "table9_conclusions_changing": int(D[(D.table == "Table 9")].conclusion_changes.sum()),
     "table11_change_range": [D[D.table == "Table 11"].change.min(), D[D.table == "Table 11"].change.max()],
     "table11_cover_point_outside_wb_ci": int(D[D.table == "Table 11"].conclusion_changes.sum())}
C.jdump(S, os.path.join(OUT, "r2_m1_summary.json"))
print(S)
print(D[D.table != "Table 6"].round(4).to_string())
