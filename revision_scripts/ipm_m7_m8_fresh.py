#!/usr/bin/env python3
"""M7/M8: fresh-question controls, full-pipeline bootstrap, dataset-cluster bootstrap, harmonised Holm families.

Controls added to the one-time fresh-question test (Table 9; 3,000 fresh questions per reader):
  * dataset-ID-only gate: the same fitting procedure (5-fold OOF threshold at lambda = 0.1, fit on all main
    questions, frozen) with one-hot dataset indicators as the only features, targets gain and necessity (LR);
  * rate-targeting threshold: each frozen gate keeps its scores, but its threshold on the fresh questions is the
    (1 - r) quantile of its fresh scores; this uses no fresh label and isolates ranking quality from the threshold.
    Two targets r: (i) the frozen gate's own 5-fold out-of-fold call rate at its threshold ("rate"); (ii) the
    nested-cross-validation call rate of the same configuration reported in Table 8 ("rate-T8"), which is the "CV"
    rate printed in Table 9. The frozen gate is a separate fit from the nested-CV gates, so (i) and (ii) differ.
Intervals:
  * question bootstrap (dataset-stratified, 10,000; as in the paper);
  * dataset-cluster bootstrap (the six datasets resampled with replacement, 10,000) for Table 6, 8 and 9 contrasts;
  * full-pipeline bootstrap (B resamples): main questions are resampled within dataset, the gate is refitted
    (5-fold OOF scores, threshold, final fit) and applied to an independently resampled set of fresh questions.
Holm-Bonferroni families:
  * confirmatory (pre-specified): the gain/GBT/D gate against a random gate at its call rate, under cross-validation
    and on fresh questions, both readers (4 tests);
  * exploratory: every other gate-vs-random comparison of Section 6.2 (7 uncertainty gates x 2 readers),
    Table 8 (11 other learned configurations x 2 readers) and Table 9 (3 other learned gates x 2 readers) (42 tests).
  p-values are two-sided one-sample t-tests of per-question differences against the exact random expectation,
  as in s3_tost_accuracy_vs_matched_random.csv.

usage: python ipm_m7_m8_fresh.py HELDOUT OUT_DIR [B_pipeline=1000] [n_jobs=2]
"""
import os
import sys
import multiprocessing as mp

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ipm_common as C  # noqa: E402
import ipm_fresh as FR  # noqa: E402

HELD, OUT = sys.argv[1:3]
BP = int(sys.argv[3]) if len(sys.argv) > 3 else 1000
NJ = int(sys.argv[4]) if len(sys.argv) > 4 else 2
TAB = os.path.join(OUT, "tables")
BQ = 10000


def onehot(df):
    return pd.DataFrame({f"ds_{d}": (df.dataset.values == d).astype(float) for d in C.DATASETS}, index=df.index)


def evaluate(r, te):
    """acc, d_vs_always, d_vs_random per question for decisions r on fresh frame te (cover match)."""
    ds = te.dataset.values
    cb, rag = te.cb_acc.values, te.rag_acc.values
    acc = np.where(r, rag, cb)
    rate = {d: r[ds == d].mean() for d in C.DATASETS}
    rd = np.array([rate[d] for d in ds])
    rnd = rd * rag + (1 - rd) * cb
    return acc, acc - rag, acc - rnd


T8RATE = {}


def load_t8_rates():
    s3 = pd.read_csv(os.path.join(OUT, "s3_main_metrics_with_ci.csv"))
    for r in s3.itertuples():
        if r.policy.startswith("learned:") and r.policy.endswith(":D"):
            _, t, k, _ = r.policy.split(":")
            T8RATE[(r.model, t, k)] = float(r.calls)


def gate_specs():
    specs = [(t, k, "D", "fixed") for t, k, _ in FR.GATES] + [(t, k, "D", "rate") for t, k, _ in FR.GATES]
    specs += [(t, k, "D", "rate-T8") for t, k, _ in FR.GATES]
    specs += [("g", "lr", "dataset", "fixed"), ("n", "lr", "dataset", "fixed")]
    return specs


def name_of(t, k, fs, mode):
    base = FR.GATE_NAME[(t, k)] if fs == "D" else f"Dataset-ID only, {'gain' if t == 'g' else 'necessity'}, LR"
    return base + {"fixed": "", "rate": " + rate-targeting (own CV rate)", "rate-T8": " + rate-targeting (Table 8 CV rate)"}[mode]


def run_all_gates(tr, te, model, seed=0):
    """Decisions on te for every gate spec; also CV call rates. Fits each (target, learner, features) once."""
    out = {}
    cache = {}
    for t, k, fs, mode in gate_specs():
        key = (t, k, fs)
        if key not in cache:
            if fs == "D":
                cache[key] = FR.fit_frozen(tr, te, t, k, seed=seed)
            else:
                cache[key] = FR.fit_frozen(tr, te, t, k, X_tr=onehot(tr), X_te=onehot(te), seed=seed)
        oof, tau, s = cache[key]
        ds_tr = tr.dataset.values
        rcv = float(np.mean([(oof > tau)[ds_tr == d].mean() for d in C.DATASETS]))
        if mode == "fixed":
            r = s > tau
        elif mode == "rate":
            r = s > np.quantile(s, 1 - rcv)
        else:
            rcv = T8RATE[(model, t, k)]
            r = s > np.quantile(s, 1 - rcv)
        out[(t, k, fs, mode)] = (r, rcv)
    return out


def pipeline_boot(model):
    load_t8_rates()
    FEm = FR.load_main_features(os.path.join(OUT, "frames"))
    tr0 = FEm[FEm.model == model].reset_index(drop=True)
    te0 = FR.fresh_frame(HELD, model)
    rng = np.random.default_rng(8000 + C.READERS.index(model))
    reps = {spec: [] for spec in gate_specs()}
    for b in range(BP):
        itr = np.concatenate([rng.choice(np.where(tr0.dataset.values == d)[0], (tr0.dataset.values == d).sum()) for d in C.DATASETS])
        ite = np.concatenate([rng.choice(np.where(te0.dataset.values == d)[0], (te0.dataset.values == d).sum()) for d in C.DATASETS])
        tr, te = tr0.iloc[itr].reset_index(drop=True), te0.iloc[ite].reset_index(drop=True)
        res = run_all_gates(tr, te, model, seed=0)
        for spec, (r, rcv) in res.items():
            acc, da, dr = evaluate(r, te)
            ds = te.dataset.values
            reps[spec].append((C.macro(acc, ds), C.macro(da, ds), C.macro(dr, ds), C.macro(r.astype(float), ds), rcv))
        if (b + 1) % 50 == 0:
            print(model, "pipeline bootstrap", b + 1, "/", BP, flush=True)
    return model, {spec: np.array(v) for spec, v in reps.items()}


if __name__ == "__main__":
    load_t8_rates()
    FEm = FR.load_main_features(os.path.join(OUT, "frames"))
    # -------------------------------------------------------------- point estimates + question/cluster bootstrap
    rows, pvals = [], []
    fresh = {}
    for model in C.READERS:
        tr = FEm[FEm.model == model].reset_index(drop=True)
        te = FR.fresh_frame(HELD, model)
        fresh[model] = te
        ds = te.dataset.values
        I = C.boot_idx(ds, BQ, seed=11)
        res = run_all_gates(tr, te, model)
        for (t, k, fs, mode), (r, rcv) in res.items():
            acc, da, dr = evaluate(r, te)
            row = {"reader": C.READER_NAME[model], "gate": name_of(t, k, fs, mode), "target": t, "learner": k, "features": fs,
                   "threshold": mode, "pre_specified": (t, k, fs, mode) == ("g", "hgb", "D", "fixed"),
                   "calls_cv": rcv, "calls_cv_nested_table8": T8RATE.get((model, t, k), np.nan) if fs == "D" else np.nan, "calls_fresh": C.macro(r.astype(float), ds), "acc": C.macro(acc, ds),
                   "d_vs_always_pts": 100 * C.macro(da, ds), "d_vs_random_pts": 100 * C.macro(dr, ds)}
            for nm, v in [("acc", acc), ("d_vs_always", da), ("d_vs_random", dr)]:
                lo, hi = C.q(C.boot_macro(v, ds, I))
                clo, chi = C.q(C.cluster_boot_macro(v, ds))
                sc = 1 if nm == "acc" else 100
                row[f"{nm}_qboot_lo"], row[f"{nm}_qboot_hi"] = sc * lo, sc * hi
                row[f"{nm}_cluster_lo"], row[f"{nm}_cluster_hi"] = sc * clo, sc * chi
            rows.append(row)
            if fs == "D" and mode == "fixed":
                pvals.append({"setting": "fresh (Table 9)", "reader": C.READER_NAME[model], "gate": f"learned:{t}:{k}:D",
                              "diff": float(dr.mean()), "p_raw": float(stats.ttest_1samp(dr, 0.0).pvalue)})
    T9 = pd.DataFrame(rows)
    ref = pd.read_csv(os.path.join(TAB, "m1_table9_fresh_gates_by_metric.csv")) if os.path.exists(os.path.join(TAB, "m1_table9_fresh_gates_by_metric.csv")) else None
    if ref is not None:
        for r in T9[(T9.features == "D") & (T9.threshold == "fixed")].itertuples():
            x = ref[(ref.reader == r.reader) & (ref.gate == r.gate) & (ref.metric == "cover")].iloc[0]
            assert abs(x.acc - r.acc) < 1e-12
    # fixed policies on fresh questions (closed book / always)
    base = []
    for model, te in fresh.items():
        base.append({"reader": C.READER_NAME[model], "closed_book": C.macro(te.cb_acc, te.dataset.values),
                     "always_retrieve": C.macro(te.rag_acc, te.dataset.values)})

    # -------------------------------------------------------------- dataset-cluster bootstrap on main-run contrasts
    A, FE, LG = C.load_main_frames(OUT)
    cl = []
    for model in C.READERS:
        def pr(p):
            return A[(A.model == model) & (A.policy == p)].sort_values(["dataset", "id"]).reset_index(drop=True)
        cb, rag = pr("closed_book"), pr("single_rag")
        ds = cb.dataset.values
        Iq = C.boot_idx(ds, BQ, seed=12345)
        pols = list(C.READER_POLICIES)
        pols.remove("random@mean_logprob")
        for p in pols + ["learned:n:hgb:D", "learned:g:lr:D"]:
            g = pr(p)
            assert (g.id.values == cb.id.values).all()
            rate = g.groupby("dataset").searched.mean()
            rd = g.dataset.map(rate).values
            rnd = rd * rag.acc.values + (1 - rd) * cb.acc.values
            for cname, d in [("vs always-retrieve", g.acc.values - rag.acc.values), ("vs random at same call rate", g.acc.values - rnd)]:
                if p == "single_rag" and cname == "vs always-retrieve":
                    continue
                cl.append({"table": "Table 8" if p.startswith("learned") else "Table 6", "reader": C.READER_NAME[model], "policy": p,
                           "contrast": cname, "diff_pts": 100 * C.macro(d, ds),
                           "qboot_lo": 100 * C.q(C.boot_macro(d, ds, Iq))[0], "qboot_hi": 100 * C.q(C.boot_macro(d, ds, Iq))[1],
                           "cluster_lo": 100 * C.q(C.cluster_boot_macro(d, ds))[0], "cluster_hi": 100 * C.q(C.cluster_boot_macro(d, ds))[1],
                           "datasets_positive": int(sum(d[ds == x].mean() > 0 for x in C.DATASETS))})
    CL = pd.DataFrame(cl)
    C.save_table(CL, TAB, "m8_cluster_bootstrap_main_contrasts")

    # -------------------------------------------------------------- harmonised Holm families
    S3 = pd.read_csv(os.path.join(OUT, "s3_tost_accuracy_vs_matched_random.csv"))
    S3 = S3[S3.delta == 0.02]
    H24 = pd.read_csv(os.path.join(OUT, "s3_learned_superiority_holm.csv"))
    hh = []
    unc = ["gate:verbal_conf", "gate:mean_logprob", "gate:min_prob", "gate:neg_entropy", "gate:no_need", "gate:consistency", "gate:probe"]
    for r in S3.itertuples():
        if r.gate in unc:
            hh.append({"setting": "CV (Section 6.2)", "reader": C.READER_NAME[r.model], "gate": r.gate, "diff": r.diff,
                       "p_raw": r.p_superiority_two_sided, "p_holm_original": r.p_sup_holm_primary, "original_family": "14 uncertainty gates"})
        elif r.gate.startswith("learned:"):
            o = H24[(H24.model == r.model) & (H24.gate == r.gate)]
            hh.append({"setting": "CV (Table 8)", "reader": C.READER_NAME[r.model], "gate": r.gate, "diff": r.diff,
                       "p_raw": r.p_superiority_two_sided, "p_holm_original": float(o.p_sup_holm_learned24.iloc[0]),
                       "original_family": "24 learned configurations"})
    for p in pvals:
        hh.append({**p, "p_holm_original": np.nan, "original_family": "none (unadjusted in Table 9)"})
    HH = pd.DataFrame(hh)
    HH["family"] = np.where(HH.gate == "learned:g:hgb:D", "confirmatory (pre-specified)", "exploratory")
    HH["p_holm_harmonised"] = np.nan
    for fam, g in HH.groupby("family"):
        HH.loc[g.index, "p_holm_harmonised"] = C.holm(g.p_raw.values)
    HH = HH.sort_values(["family", "setting", "reader", "p_raw"]).reset_index(drop=True)
    assert (HH.family == "confirmatory (pre-specified)").sum() == 4 and (HH.family == "exploratory").sum() == 42
    C.save_table(HH, TAB, "m8_holm_harmonised_families")

    # -------------------------------------------------------------- full-pipeline bootstrap (refit inside each resample)
    if BP > 0:
        # spawn, not fork: the parent has already started OpenMP threads (HistGradientBoosting), and forked
        # children of an OpenMP process can deadlock
        with mp.get_context("spawn").Pool(min(NJ, len(C.READERS))) as pool:
            boots = dict(pool.map(pipeline_boot, C.READERS))
        for i, r in T9.iterrows():
            model = [m for m in C.READERS if C.READER_NAME[m] == r.reader][0]
            spec = (r.target, r.learner, r.features, r.threshold)
            Bv = boots[model][spec]
            for j, nm in enumerate(["acc", "d_vs_always", "d_vs_random", "calls_fresh"]):
                sc = 100 if nm.startswith("d_") else 1
                T9.loc[i, f"{nm}_pipeline_lo"], T9.loc[i, f"{nm}_pipeline_hi"] = sc * np.quantile(Bv[:, j], .025), sc * np.quantile(Bv[:, j], .975)
            T9.loc[i, "calls_cv_pipeline_lo"], T9.loc[i, "calls_cv_pipeline_hi"] = np.quantile(Bv[:, 4], .025), np.quantile(Bv[:, 4], .975)
            T9.loc[i, "pipeline_B"] = BP
    C.save_table(T9, TAB, "m7_table9_fresh_controls_and_intervals")
    C.save_table(pd.DataFrame(base), TAB, "m7_fresh_fixed_policies")
    C.jdump({"table9_extended": T9.round(4).to_dict("records"), "fresh_fixed": base,
             "holm_harmonised": HH.round(5).to_dict("records"),
             "cluster_bootstrap_main": CL.round(3).to_dict("records"), "pipeline_B": BP},
            os.path.join(OUT, "m7_m8_summary.json"))
    cols = ["reader", "gate", "calls_cv", "calls_fresh", "acc", "d_vs_always_pts", "d_vs_always_qboot_lo", "d_vs_always_qboot_hi",
            "d_vs_always_cluster_lo", "d_vs_always_cluster_hi", "d_vs_random_pts", "d_vs_random_cluster_lo", "d_vs_random_cluster_hi"]
    cols += [c for c in T9.columns if "pipeline" in c and c.startswith("d_")]
    print(T9[cols].round(2).to_string())
    print(HH[["family", "setting", "reader", "gate", "diff", "p_raw", "p_holm_original", "p_holm_harmonised"]].round(4).to_string())
