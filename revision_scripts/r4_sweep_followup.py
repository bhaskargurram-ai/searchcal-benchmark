#!/usr/bin/env python3
"""TACL A6 follow-up on the returned sweep (CPU): is the baseline result driven by the selection rule?

  1. every theta on the main questions against always-retrieve (paired, in sample: the most favourable view of the
     baselines), with bootstrap intervals;
  2. the theta each of three selection rules picks, with its 5-fold cross-fitted main-run accuracy against
     always-retrieve: U per call (job 08's rule: acc - 0.1 x calls), U per searched question (the gates' rule:
     acc - 0.1 x 1[any call]) and accuracy alone;
  3. drift: the four archived E1 configurations (FLARE 0.3, 0.5; DRAGIN-lite 1.0, 1.5) against their re-runs.
-> revision_outputs/tables/r4g_a6_theta_vs_always, r4g_a6_selection_rules, r4g_a6_drift
usage: python r4_sweep_followup.py OUT_DIR RUNS HELDOUT R4_OUTPUTS
"""
import gzip
import json
import os
import sys

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ipm_common as C  # noqa: E402
import r2_common as R  # noqa: E402

OUT, RUNS, HELD, R4 = sys.argv[1:5]
TAB = os.path.join(OUT, "tables")
B = 2000
fr = R.frames_cached(OUT, RUNS, HELD, os.path.join(os.path.dirname(RUNS), "r2_frames.pkl"))
KEYS = {"qwen2.5-7b-it": "qwen", "llama3.1-8b-it": "llama"}
RULES = {"U per call (job 08)": lambda a, c: a - 0.1 * c, "U per searched question (gates' rule)": lambda a, c: a - 0.1 * (c > 0),
         "accuracy only": lambda a, c: a}
t1, t2, t3 = [], [], []
for model in C.READERS:
    tm = fr[("main", model)].set_index("id")
    ds = tm.dataset.values
    rag = tm.rag_cover.values.astype(float)
    I = C.boot_idx(ds, B, seed=707)
    M = pd.DataFrame([json.loads(l) for l in gzip.open(os.path.join(R4, "sweep", f"{KEYS[model]}_main.jsonl.gz"), "rt")])
    for meth, g in M.groupby("method"):
        ths = sorted(g.theta.unique())
        P = {t: g[g.theta == t].set_index("id").loc[tm.index] for t in ths}
        for t in ths:
            d = P[t].cover.values - rag
            lo, hi = C.q(C.boot_macro(d, ds, I))
            t1.append({"reader": C.READER_NAME[model], "method": meth, "theta": t, "acc": C.macro(P[t].cover.values.astype(float), ds),
                       "calls": C.macro(P[t].n_calls.values.astype(float), ds), "searched": C.macro((P[t].n_calls.values > 0).astype(float), ds),
                       "d_vs_always_pts": 100 * C.macro(d, ds), "d_lo": 100 * lo, "d_hi": 100 * hi})
        for rn, uf in RULES.items():
            full = {t: C.macro(uf(P[t].cover.values, P[t].n_calls.values), ds) for t in ths}
            acc_cf, calls_cf = np.zeros(len(tm)), np.zeros(len(tm))
            for a_, b_ in StratifiedKFold(5, shuffle=True, random_state=0).split(np.zeros(len(tm)), ds):
                u = {t: C.macro(uf(P[t].cover.values[a_], P[t].n_calls.values[a_]), ds[a_]) for t in ths}
                tb = max(u, key=lambda t: (u[t], -t))
                acc_cf[b_], calls_cf[b_] = P[tb].cover.values[b_], P[tb].n_calls.values[b_]
            d = acc_cf - rag
            lo, hi = C.q(C.boot_macro(d, ds, I))
            t2.append({"reader": C.READER_NAME[model], "method": meth, "rule": rn, "theta_on_all_main": max(full, key=lambda t: (full[t], -t)),
                       "crossfit_acc": C.macro(acc_cf, ds), "crossfit_calls": C.macro(calls_cf, ds),
                       "crossfit_d_vs_always_pts": 100 * C.macro(d, ds), "d_lo": 100 * lo, "d_hi": 100 * hi})
        for t in ({"flare": [0.3, 0.5], "dragin_lite": [1.0, 1.5]}[meth]):
            fname = os.path.join(RUNS, "e1", model, "e5")
            rows = []
            for d_ in C.DATASETS:
                p = os.path.join(fname, d_, f"{meth}_at_{t}.jsonl")
                if os.path.exists(p):
                    rows += C.jl(p)
            if not rows:
                continue
            a = {r["id"]: r for r in rows}
            ids = [i for i in tm.index if i in a]
            old = np.array([C.score_cover(a[i]["answer"], a[i]["_answers"]) for i in ids], float)
            new = P[t].loc[ids].cover.values.astype(float)
            dd = tm.loc[ids].dataset.values
            t3.append({"reader": C.READER_NAME[model], "method": meth, "theta": t, "n": len(ids),
                       "acc_archived_e1": C.macro(old, dd), "acc_rerun": C.macro(new, dd),
                       "calls_archived_e1": C.macro(np.array([a[i].get("n_calls", 0) for i in ids], float), dd),
                       "calls_rerun": C.macro(P[t].loc[ids].n_calls.values.astype(float), dd),
                       "answers_identical": float(np.mean([C.norm(a[i]["answer"]) == C.norm(x) for i, x in zip(ids, P[t].loc[ids].answer)]))})
for df, n in ((t1, "r4g_a6_theta_vs_always"), (t2, "r4g_a6_selection_rules"), (t3, "r4g_a6_drift")):
    C.save_table(pd.DataFrame(df), TAB, n)
T1 = pd.DataFrame(t1)
best = T1.loc[T1.groupby(["reader", "method"]).d_vs_always_pts.idxmax()]
print(best.round(3).to_string())
print(pd.DataFrame(t2).round(3).to_string())
print(pd.DataFrame(t3).round(3).to_string())
