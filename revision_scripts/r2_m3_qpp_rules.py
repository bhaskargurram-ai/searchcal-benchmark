#!/usr/bin/env python3
"""R2-M3: retrieval-side (QPP) features, retrieve-iff-multi-hop rule and PopQA popularity gate (CPU only).

What the saved runs contain (checked over every run file, main and fresh):
  * no retrieval scores: single-step retrieval records keep only the ranked top-5 passage IDs (`doc_ids`), so
    score-based QPP features (top-1 score, top-1 minus top-2 margin, NQC/score dispersion) cannot be computed
    without re-running the retriever, which this round does not do;
  * PopQA popularity `_meta.s_pop` is saved for all 500 main and 500 fresh PopQA questions (no other dataset).
Gates built here:
  * QPP proxy (exploratory): number of separate passage-ID runs in the top 5 (IDs sorted; a gap > 10 starts a new
    run; Wikipedia-2018 passages of one article have consecutive IDs, so this approximates how many articles the
    top 5 span). Needs the retrieval step but not the reading call. Direction and threshold are chosen on training
    folds (sign of the correlation with gain, then the lambda = 0.1 utility rule); main = 5-fold cross-fitting,
    fresh = direction and threshold from all main questions, frozen.
  * Retrieve-iff-multi-hop rule: search on HotpotQA, 2WikiMultihopQA and MuSiQue, closed book otherwise.
  * PopQA popularity gate: retrieve iff log10(s_pop) is below a threshold (Mallen et al.'s adaptive retrieval),
    evaluated on PopQA only; main = 5-fold cross-fitting within PopQA, fresh = threshold from all main PopQA.
Columns: AUROC for necessity n(x), positive gain g+(x) and F vs H within U (score oriented so that higher means
retrieve; a rule is a 0/1 score); accuracy and differences in points with dataset-stratified bootstrap 95% CIs
(10,000); differences from random gates at the same per-dataset rate and at the same overall rate (exact
expectations). Reference rows: always retrieve, the mean-logprob gate and the pre-specified learned gain gate.

usage: python r2_m3_qpp_rules.py OUT_DIR RUNS HELDOUT
"""
import os
import sys

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ipm_common as C  # noqa: E402
import r2_common as R  # noqa: E402
from an_learned import pick_tau  # noqa: E402

OUT, RUNS, HELD = sys.argv[1:4]
TAB = os.path.join(OUT, "tables")
B = 10000


def runs_in_top5(ids, gap=10):
    s = sorted(ids)
    return 1 + sum(b - a > gap for a, b in zip(s, s[1:])) if s else np.nan


def orient_and_tau(x, df):
    g = df.rag_cover.values - df.a0g.values
    sign = 1.0 if np.corrcoef(x, g)[0, 1] >= 0 else -1.0
    return sign, pick_tau(sign * x, df.cb_cover.values, df.rag_cover.values, R.LAM)


def single_feature_gate(x_tr, tr, x_te=None, seed=0):
    """Cross-fitted decisions on tr (x_te None) or frozen decisions on te. Returns (decisions, oriented score)."""
    if x_te is not None:
        sign, tau = orient_and_tau(x_tr, tr)
        return sign * x_te > tau, sign * x_te
    dec, sc = np.zeros(len(tr), bool), np.zeros(len(tr))
    strata = tr.dataset.values if tr.dataset.nunique() > 1 else np.where(tr.n_correct >= 6, "K", "U")
    for a, b in StratifiedKFold(5, shuffle=True, random_state=seed).split(x_tr.reshape(-1, 1), strata):
        sign, tau = orient_and_tau(x_tr[a], tr.iloc[a])
        sc[b] = sign * x_tr[b]
        dec[b] = sc[b] > tau
    return dec, sc


def ci(v, ds, I):
    return C.q(C.boot_macro(v, ds, I))


def row(name, kind, scope, split, model, df, dec, score, I):
    ds = df.dataset.values
    ev = R.evaluate(dec, df)
    U = df.n_correct.values <= 2
    F = (U & (df.rag_cover.values == 1)).astype(int)
    r = {"split": split, "reader": C.READER_NAME[model], "scope": scope, "gate": name, "kind": kind,
         "auroc_necessity": C.auroc(score, R.necessity(df)), "auroc_gain_gplus": C.auroc(score, R.gplus(df)),
         "auroc_F_vs_H_within_U": C.auroc(np.asarray(score)[U], F[U]),
         "calls": C.macro(np.asarray(dec, float), ds), "acc": C.macro(ev["acc"], ds)}
    r["acc_lo"], r["acc_hi"] = ci(ev["acc"], ds, I)
    for k, nm in [("d_always", "d_vs_always"), ("d_rand_ds", "d_vs_random_same_dataset_rates"),
                  ("d_rand_all", "d_vs_random_same_overall_rate")]:
        r[nm + "_pts"] = 100 * C.macro(ev[k], ds)
        lo, hi = ci(ev[k], ds, I)
        r[nm + "_lo"], r[nm + "_hi"] = 100 * lo, 100 * hi
    return r


fr = R.frames_cached(OUT, RUNS, HELD, os.path.join(os.path.dirname(RUNS), "r2_frames.pkl"))
rows = []
for model in C.READERS:
    tr = fr[("main", model)]
    for split in ("main", "fresh"):
        df = fr[(split, model)]
        ds = df.dataset.values
        I = C.boot_idx(ds, B, seed=31)
        x = df.doc_ids.map(runs_in_top5).values.astype(float)
        if split == "main":
            dq, sq = single_feature_gate(x, df)
        else:
            dq, sq = single_feature_gate(tr.doc_ids.map(runs_in_top5).values.astype(float), tr, x)
        rows.append(row("QPP proxy: passage-ID runs in top 5", "retrieval-side (exploratory)", "all six datasets",
                        split, model, df, dq, sq, I))
        mh = df.dataset.isin(R.MULTIHOP).values
        rows.append(row("Retrieve iff multi-hop dataset", "deterministic rule", "all six datasets", split, model, df,
                        mh, mh.astype(float), I))
        for p, nm, sc in [("always", "Always retrieve", np.ones(len(df))),
                          ("gate:mean_logprob", "Mean-logprob gate", -df.mean_logprob.values),
                          ("learned:g:hgb:D", "Learned gain GBT (pre-specified)", None)]:
            dec = np.ones(len(df), bool) if p == "always" else df["dec:" + p].values
            rows.append(row(nm, "reference", "all six datasets", split, model, df, dec,
                            dec.astype(float) if sc is None else sc, I))
        # ---------------- PopQA popularity gate
        pq = df[df.dataset == "popqa"].reset_index(drop=True)
        Ip = C.boot_idx(pq.dataset.values, B, seed=32)
        lp = np.log10(pq.s_pop.values.astype(float))
        trp = tr[tr.dataset == "popqa"].reset_index(drop=True)
        if split == "main":
            dp, sp = single_feature_gate(lp, pq)
        else:
            dp, sp = single_feature_gate(np.log10(trp.s_pop.values.astype(float)), trp, lp)
        rows.append(row("PopQA popularity gate (log10 s_pop)", "metadata gate", "PopQA only", split, model, pq, dp, sp, Ip))
        for p, nm, sc in [("always", "Always retrieve", np.ones(len(pq))),
                          ("gate:mean_logprob", "Mean-logprob gate", -pq.mean_logprob.values),
                          ("learned:g:hgb:D", "Learned gain GBT (pre-specified)", None)]:
            dec = np.ones(len(pq), bool) if p == "always" else pq["dec:" + p].values
            rows.append(row(nm, "reference", "PopQA only", split, model, pq, dec,
                            dec.astype(float) if sc is None else sc, Ip))
        print(model, split, flush=True)

T = pd.DataFrame(rows)
C.save_table(T, TAB, "r2_m3_qpp_and_rule_baselines")
avail = pd.DataFrame([
    {"feature": "top-1 retrieval score", "saved": False, "note": "single-step records keep only passage IDs"},
    {"feature": "top-1 minus top-2 margin", "saved": False, "note": "needs scores"},
    {"feature": "score dispersion / NQC", "saved": False, "note": "needs scores"},
    {"feature": "top-5 passage IDs", "saved": True, "note": "main and fresh single_rag runs; used for the passage-ID-run proxy"},
    {"feature": "PopQA popularity s_pop", "saved": True, "note": "all 500 main and 500 fresh PopQA questions; no other dataset"}])
C.save_table(avail, TAB, "r2_m3_feature_availability")
C.jdump({"rows": T.round(4).to_dict("records"), "availability": avail.to_dict("records")}, os.path.join(OUT, "r2_m3_summary.json"))
cols = ["split", "reader", "scope", "gate", "auroc_necessity", "auroc_gain_gplus", "auroc_F_vs_H_within_U", "calls", "acc",
        "d_vs_always_pts", "d_vs_always_lo", "d_vs_always_hi", "d_vs_random_same_overall_rate_pts"]
print(T[cols].round(3).to_string())
