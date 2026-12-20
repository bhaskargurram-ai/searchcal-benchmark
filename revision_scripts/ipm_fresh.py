"""Fresh-question (G6) helpers shared by the M1 and M7/M8 analyses.

Re-creates the frozen gates of gpu_bundle/g6_score_heldout.py exactly: each gate is fitted on all 3,000
main questions of a reader, its threshold tau is chosen on 5-fold out-of-fold scores of those questions
(maximising U_0.1 = acc - 0.1 calls), and it is applied once to the 3,000 fresh questions.
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from an_learned import build_X, fit_predict, pick_tau
from ipm_common import DATASETS, jl, rescore

GATES = [("g", "hgb", True), ("g", "lr", False), ("n", "hgb", False), ("n", "lr", False)]
GATE_NAME = {("g", "hgb"): "Gain, GBT (pre-specified)", ("g", "lr"): "Gain, LR",
             ("n", "hgb"): "Necessity, GBT", ("n", "lr"): "Necessity, LR"}
LAM = 0.1


def fresh_frame(heldout, model):
    """Fresh-question features (as in g6_score_heldout.fresh_features) plus answers and gold aliases."""
    rows = []
    for ds in DATASETS:
        cb = {r["id"]: r for r in jl(os.path.join(heldout, "e1", model, "none", ds, "closed_book.jsonl"))}
        rag = {r["id"]: r for r in jl(os.path.join(heldout, "e1", model, "e5", ds, "single_rag.jsonl"))}
        lab = {r["id"]: r for r in jl(os.path.join(heldout, "labels", model, ds + ".jsonl"))}
        pp = os.path.join(heldout, "probe", model, ds + ".jsonl")
        probe = {r["id"]: r["score"] for r in jl(pp)} if os.path.exists(pp) else {}
        for i in sorted(set(cb) & set(rag) & set(lab)):
            c, x = cb[i], cb[i].get("extra", {})
            rows.append({"model": model, "dataset": ds, "id": i, "question": c.get("_question", ""),
                         "cb_answer": c.get("answer", ""), "rag_answer": rag[i].get("answer", ""), "gold": c["_answers"],
                         "cb_gen_tokens": c.get("gen_tokens", 0), "mean_logprob": x.get("mean_logprob", np.nan),
                         "min_prob": x.get("min_prob", np.nan), "mean_entropy": x.get("mean_entropy", np.nan),
                         "verbal_conf": x.get("verbal_conf", np.nan), "p_need": x.get("p_need", np.nan),
                         "probe": probe.get(i, np.nan), "consistency": lab[i]["consistency"], "n_correct": lab[i]["n_correct"],
                         "a0g": float(lab[i]["cb_greedy_correct"]), "cb_acc": c["acc"], "rag_acc": rag[i]["acc"],
                         "cb_abstained": float(bool(c.get("abstained"))), "rag_abstained": float(bool(rag[i].get("abstained"))),
                         "cb_tokens": c.get("prompt_tokens", 0) + c.get("gen_tokens", 0),
                         "rag_tokens": rag[i].get("prompt_tokens", 0) + rag[i].get("gen_tokens", 0)})
    te = pd.DataFrame(rows)
    for side in ("cb", "rag"):
        s = rescore(te[side + "_answer"].values, te.gold.values)
        for m, v in s.items():
            te[f"{side}_{m}"] = v
    assert (te.cb_cover == te.cb_acc).all() and (te.rag_cover == te.rag_acc).all(), "fresh rescoring does not reproduce acc"
    return te


def strata_of(tr):
    return tr.dataset.astype(str).values + "_" + np.where(tr.n_correct >= 6, "K", np.where(tr.n_correct <= 2, "U", "A"))


def target_of(tr, target):
    return (tr.n_correct.values < 6).astype(int) if target == "n" else (tr.rag_acc.values - tr.a0g.values)


def fit_frozen(tr, te, target, kind, X_tr=None, X_te=None, seed=0):
    """Returns (oof scores on main, tau, fresh scores). X_* default to the D feature set."""
    if X_tr is None:
        Xtr = build_X(tr)["D"]
        Xte = build_X(te)["D"][Xtr.columns]
    else:
        Xtr, Xte = X_tr, X_te
    y = target_of(tr, target)
    oof = np.full(len(tr), np.nan)
    for itr, ite in StratifiedKFold(5, shuffle=True, random_state=seed).split(Xtr.values, strata_of(tr)):
        oof[ite] = fit_predict(kind, target, Xtr.values[itr], y[itr], Xtr.values[ite], seed)
    tau = pick_tau(oof, tr.cb_acc.values, tr.rag_acc.values, LAM)
    s = fit_predict(kind, target, Xtr.values, y, Xte.values, seed)
    return oof, tau, s


def load_main_features(frames_dir):
    f = pd.read_csv(os.path.join(frames_dir, "e1_reader_features.csv.gz"), keep_default_na=False, na_values=[""])
    for c in f.columns:
        if f[c].dtype == object:
            f[c] = f[c].fillna("")
    return f
