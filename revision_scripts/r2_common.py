"""Round 2 (CPU only): shared per-question frames for main and fresh questions, both readers.

Every frame has one row per question with closed-book (cb_*) and single-retrieval (rag_*) correctness under
cover match and whole-word match, the K/A/U sample count, greedy closed-book correctness a0g, PopQA popularity
(s_pop, PopQA only), the top-5 passage IDs of the single retrieval call, and the gate decisions:

  main  : decisions of the released cross-validated gates (policy frames: gate:mean_logprob and the four learned
          D gates, nested 5x5 CV) and of dataset-ID-only gates fitted here by 5-fold cross-fitting (inner 5-fold
          OOF threshold at lambda = 0.1, as for every other gate);
  fresh : the frozen gates of Table 9 (fit on all 3,000 main questions, OOF threshold, applied once), a frozen
          mean-logprob gate (threshold chosen on all main questions by the same rule) and frozen dataset-ID gates.
No model is run.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ipm_common as C  # noqa: E402
import ipm_fresh as FR  # noqa: E402
from an_learned import pick_tau  # noqa: E402

LAM = 0.1
LEARNED = ["learned:g:hgb:D", "learned:g:lr:D", "learned:n:hgb:D", "learned:n:lr:D"]
GATE_LABEL = {"closed_book": "Closed book", "always": "Always retrieve",
              "learned:g:hgb:D": "Learned gain GBT (pre-specified)", "learned:g:lr:D": "Learned gain LR",
              "learned:n:hgb:D": "Learned necessity GBT", "learned:n:lr:D": "Learned necessity LR",
              "gate:mean_logprob": "Mean-logprob gate", "dsid:g": "Dataset-ID-only gate (gain)",
              "dsid:n": "Dataset-ID-only gate (necessity)"}
MULTIHOP = {"hotpotqa", "2wiki", "musique"}


def onehot(df):
    return pd.DataFrame({f"ds_{d}": (df.dataset.values == d).astype(float) for d in C.DATASETS}, index=df.index)


def _retrieval_meta(root, model, ids):
    """s_pop and top-5 passage IDs of the single retrieval call."""
    out = {}
    for ds in C.DATASETS:
        for r in C.jl(os.path.join(root, "e1", model, "e5", ds, "single_rag.jsonl")):
            if r["id"] in ids:
                docs = r.get("doc_ids") or [[]]
                out[r["id"]] = (r.get("_meta", {}).get("s_pop"), [int(x) for x in (docs[0] if docs else [])])
    return out


def _add_scores(df):
    for side in ("cb", "rag"):
        s = C.rescore(df[side + "_answer"].values, df.gold.values)
        for m in ("cover", "wb"):
            df[f"{side}_{m}"] = s[m]
    return df


def cross_fit_gate(tr, X, target, kind, seed=0, k=5):
    """5-fold cross-fitted decisions on tr: each outer fold is decided by a gate fitted (with its own inner OOF
    threshold) on the other four folds."""
    dec = np.zeros(len(tr), bool)
    for itr, ite in StratifiedKFold(k, shuffle=True, random_state=seed).split(X.values, FR.strata_of(tr)):
        a, b = tr.iloc[itr].reset_index(drop=True), tr.iloc[ite].reset_index(drop=True)
        _, tau, s = FR.fit_frozen(a, b, target, kind, X_tr=X.iloc[itr].reset_index(drop=True),
                                  X_te=X.iloc[ite].reset_index(drop=True), seed=seed)
        dec[ite] = s > tau
    return dec


def main_frame(out_dir, runs_root, model):
    FE = FR.load_main_features(os.path.join(out_dir, "frames"))
    tr = FE[FE.model == model].sort_values(["dataset", "id"]).reset_index(drop=True)
    gold = C.gold_map(runs_root, model)
    tr["gold"] = [gold[i] for i in tr.id]
    tr = _add_scores(tr)
    assert (tr.cb_cover == tr.cb_acc).all() and (tr.rag_cover == tr.rag_acc).all()
    meta = _retrieval_meta(runs_root, model, set(tr.id))
    tr["s_pop"] = [meta[i][0] for i in tr.id]
    tr["doc_ids"] = [meta[i][1] for i in tr.id]
    A, _, _ = C.load_main_frames(out_dir)
    A = A[A.model == model]
    for p in LEARNED + ["gate:mean_logprob"]:
        g = A[A.policy == p].set_index("id").loc[tr.id]
        dec = g.searched.values > 0
        assert np.allclose(np.where(dec, tr.rag_acc, tr.cb_acc), g.acc.values), p
        tr["dec:" + p] = dec
    for t in ("g", "n"):
        tr["dec:dsid:" + t] = cross_fit_gate(tr, onehot(tr), t, "lr")
    return tr


def fresh_frame(heldout, out_dir, model):
    FE = FR.load_main_features(os.path.join(out_dir, "frames"))
    tr = FE[FE.model == model].reset_index(drop=True)
    te = FR.fresh_frame(heldout, model).sort_values(["dataset", "id"]).reset_index(drop=True)
    meta = _retrieval_meta(heldout, model, set(te.id))
    te["s_pop"] = [meta[i][0] for i in te.id]
    te["doc_ids"] = [meta[i][1] for i in te.id]
    for p in LEARNED:
        _, t, k, _ = p.split(":")
        _, tau, s = FR.fit_frozen(tr, te, t, k)
        te["dec:" + p] = s > tau
    tau = pick_tau(-tr.mean_logprob.values, tr.cb_acc.values, tr.rag_acc.values, LAM)
    te["dec:gate:mean_logprob"] = -te.mean_logprob.values > tau
    for t in ("g", "n"):
        _, tau, s = FR.fit_frozen(tr, te, t, "lr", X_tr=onehot(tr), X_te=onehot(te))
        te["dec:dsid:" + t] = s > tau
    return te


def evaluate(dec, df, metric="cover"):
    """Per-question accuracy, difference from always-retrieve and from a random gate at the same per-dataset call
    rate (exact expectation) and at the same overall call rate."""
    dec = np.asarray(dec, bool)
    cb, rag, ds = df[f"cb_{metric}"].values, df[f"rag_{metric}"].values, df.dataset.values
    acc = np.where(dec, rag, cb)
    rate = {d: dec[ds == d].mean() for d in C.DATASETS if (ds == d).any()}
    rd = np.array([rate[d] for d in ds])
    rg = C.macro(dec.astype(float), ds)
    return {"acc": acc, "d_always": acc - rag, "d_rand_ds": acc - (rd * rag + (1 - rd) * cb),
            "d_rand_all": acc - (rg * rag + (1 - rg) * cb)}


def gplus(df):
    return ((df.rag_cover.values == 1) & (df.a0g.values == 0)).astype(int)


def necessity(df):
    return (df.n_correct.values < 6).astype(int)


def frames_cached(out_dir, runs_root, heldout, cache):
    """Builds (or loads) the main and fresh frames for both readers."""
    if os.path.exists(cache):
        return pd.read_pickle(cache)
    fr = {}
    for m in C.READERS:
        fr[("main", m)] = main_frame(out_dir, runs_root, m)
        fr[("fresh", m)] = fresh_frame(heldout, out_dir, m)
        print("frames", m, flush=True)
    pd.to_pickle(fr, cache)
    return fr
