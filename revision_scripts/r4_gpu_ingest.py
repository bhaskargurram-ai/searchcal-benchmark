#!/usr/bin/env python3
"""TACL revision, Round 4: ingest the RunPod outputs of jobs 05-09 (kit r4) and write the result tables (CPU).

  A1  r4g_a1_gain_targets       gain AUROC of every Table 2 signal against (a) the greedy g+, (b) g+ with a1 the
                                majority of 8 sampled single-retrieval answers, (c) the continuous p1 - p0 (AUROC for
                                p1 - p0 > 0.25, and Spearman); the empirical ceilings (p0 alone; half-sample oracle)
      r4g_a1_reliability        test-retest kappa of the sampled gain labels between draws 1-4 and 5-8; drift checks
  A3  r4g_a3_exact_index        g+ on the exact index vs the archived index; Table 4 (QPP gates) with exact-index labels
  A2  r4g_a2_judge_calibration  judge vs the two human annotators (rows where they agree)
      r4g_a2_judged_auroc       necessity and gain AUROC on the 600-question subsample under cover, whole-word, judge
  A4  r4g_a4_agents_b0          agent-protocol accuracy with no call allowed, vs the archived plain-prompt closed book
  A5  r4g_a5_native             R1-Searcher on its own stack (only if job 09 ran)
  A6  r4g_a6_sweep_main, r4g_a6_sweep_fresh   tuned FLARE / DRAGIN-lite
summary -> r4_gpu_summary.json (in OUT_DIR, or next to TAB_DIR when that is given)

usage: python r4_gpu_ingest.py OUT_DIR RUNS HELDOUT R4_OUTPUTS [TAB_DIR]
"""
import gzip
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ipm_common as C  # noqa: E402
import ipm_fresh as FR  # noqa: E402
import r2_common as R  # noqa: E402
from an_learned import build_X, pick_tau  # noqa: E402

OUT, RUNS, HELD, R4 = sys.argv[1:5]
TAB = sys.argv[5] if len(sys.argv) > 5 else os.path.join(OUT, "tables")
SUMF = os.path.join(OUT if len(sys.argv) <= 5 else os.path.dirname(TAB.rstrip("/")), "r4_gpu_summary.json")
os.makedirs(TAB, exist_ok=True)
B = 2000
KEYS = {"qwen2.5-7b-it": "qwen", "llama3.1-8b-it": "llama"}
jlz = lambda p: [json.loads(l) for l in gzip.open(p, "rt")] if os.path.exists(p) else []
fr = R.frames_cached(OUT, RUNS, HELD, os.path.join(os.path.dirname(RUNS), "r2_frames.pkl"))
FE = FR.load_main_features(os.path.join(OUT, "frames"))
LG = C.load_main_frames(OUT)[2]["store"]
RP3 = os.path.join(OUT, "runpod_r3", "outputs")
S = {"inputs": R4}
SIG = {"Verbal confidence": lambda f: -f.verbal_conf, "Need-search prompt": lambda f: f.p_need,
       "Mean log-probability": lambda f: -f.mean_logprob, "Minimum token probability": lambda f: -f.min_prob,
       "Entropy": lambda f: f.mean_entropy, "Self-consistency (8 samples)": lambda f: -f.consistency,
       "Linear probe": lambda f: -f.probe}


def kappa(a, b):
    a, b = np.asarray(a), np.asarray(b)
    cats = sorted(set(a) | set(b))
    po = np.mean(a == b)
    pe = sum(np.mean(a == c) * np.mean(b == c) for c in cats)
    return float((po - pe) / (1 - pe)) if pe < 1 else 1.0


def macro_auc(s, y, ds):
    return float(np.nanmean([C.auroc(s[ds == d], y[ds == d]) for d in C.DATASETS if (ds == d).any()]))


def tr_file_order(model):
    return FE[FE.model == model].reset_index(drop=True)


def signals(split, model, df):
    sc = {nm: np.asarray(f(df), float) for nm, f in SIG.items()}
    for p in R.LEARNED:
        if split == "main":
            sc[R.GATE_LABEL[p]] = np.asarray(LG[(model, p)]["score"], float)
        else:
            _, t, k, _ = p.split(":")
            sc[R.GATE_LABEL[p]] = FR.fit_frozen(tr_file_order(model), df, t, k)[2]
    return sc


def labels(root, model):
    return {r["id"]: r for ds in C.DATASETS for r in C.jl(os.path.join(root, "labels", model, ds + ".jsonl"))}


# ====================================================================== A1 + A3 (job 05)
a1, rel, a3_rows = [], [], []
RD = {(s, m): {r["id"]: r for r in jlz(os.path.join(R4, "rag_draws", f"{KEYS[m]}_{s}.jsonl.gz"))} for s in ("main", "fresh") for m in C.READERS}
if all(RD.values()):
    for model in C.READERS:
        for split in ("main", "fresh"):
            df, rd = fr[(split, model)], RD[(split, model)]
            ds = df.dataset.values
            p0 = df.n_correct.values / 8.0
            a0 = df.a0g.values.astype(int)
            draws = np.array([[x["cover"] for x in rd[i]["draws_ivf"]] for i in df.id])
            p1 = draws.mean(1)
            pA, pB = draws[:, :4].mean(1), draws[:, 4:].mean(1)
            g_greedy = R.gplus(df)
            g_maj = ((p1 > 0.5) & (a0 == 0)).astype(int)
            g_cont = (p1 - p0 > 0.25).astype(int)
            gA, gB = ((pA >= 0.5) & (a0 == 0)).astype(int), ((pB >= 0.5) & (a0 == 0)).astype(int)
            cA, cB = (pA - p0 > 0.25).astype(int), (pB - p0 > 0.25).astype(int)
            ivf_g = np.array([rd[i]["greedy_ivf"]["cover"] for i in df.id])
            arch = labels(RUNS if split == "main" else HELD, model)
            rel.append({"split": split, "reader": C.READER_NAME[model],
                        "greedy_a1_identical_to_archived": float(np.mean([C.norm(rd[i]["greedy_ivf"]["text"]) == C.norm(a) for i, a in zip(df.id, df.rag_answer)])),
                        "greedy_a1_correctness_same_as_archived": float(np.mean(ivf_g == df.rag_cover.values)),
                        "mean_p1": float(p1.mean()), "share_p1_strictly_between_0_and_1": float(np.mean((p1 > 0) & (p1 < 1))),
                        "kappa_gplus_majority_draws1to4_vs_5to8": kappa(gA, gB), "agreement_gplus_halves": float(np.mean(gA == gB)),
                        "kappa_gain_gt_0.25_draws1to4_vs_5to8": kappa(cA, cB),
                        "kappa_gplus_greedy_vs_majority8": kappa(g_greedy, g_maj), "gplus_rate_greedy": C.macro(g_greedy.astype(float), ds),
                        "gplus_rate_majority": C.macro(g_maj.astype(float), ds), "rate_gain_gt_0.25": C.macro(g_cont.astype(float), ds),
                        "ceiling_auroc_p0_only_vs_majority": C.auroc(-p0, g_maj), "ceiling_auroc_p0_only_vs_gain_gt_0.25": C.auroc(-p0, g_cont),
                        "halfsample_oracle_auroc_(pA-p0)_vs_gB": C.auroc(pA - p0, gB), "halfsample_oracle_auroc_(pA-p0)_vs_cB": C.auroc(pA - p0, cB),
                        "n_archived_labels": len(arch)})
            for nm, s in signals(split, model, df).items():
                a1.append({"split": split, "reader": C.READER_NAME[model], "signal": nm,
                           "auroc_gplus_greedy": C.auroc(s, g_greedy), "auroc_gplus_majority8": C.auroc(s, g_maj),
                           "auroc_gain_gt_0.25": C.auroc(s, g_cont), "spearman_gain_p1_minus_p0": float(stats.spearmanr(s, p1 - p0).correlation),
                           "auroc_gplus_majority8_within": macro_auc(s, g_maj, ds), "auroc_necessity": C.auroc(s, R.necessity(df))})
            # ---- A3: exact index
            ex = np.array([rd[i]["greedy_exact"]["cover"] for i in df.id])
            a3_rows.append({"split": split, "reader": C.READER_NAME[model], "a1_acc_archived_index": C.macro(df.rag_cover.values.astype(float), ds),
                            "a1_acc_rerun_same_passages": C.macro(ivf_g, ds), "a1_acc_exact_index": C.macro(ex, ds),
                            "a1_correctness_agreement_archived_vs_exact": float(np.mean(df.rag_cover.values == ex)),
                            "gplus_agreement_archived_vs_exact": float(np.mean(g_greedy == ((ex == 1) & (a0 == 0)))),
                            "kappa_gplus_archived_vs_exact": kappa(g_greedy, ((ex == 1) & (a0 == 0)).astype(int)),
                            "same_top5_ids": float(np.mean([set(rd[i]["doc_ids_ivf"]) == set(rd[i]["doc_ids_exact"]) for i in df.id]))})
    C.save_table(pd.DataFrame(a1), TAB, "r4g_a1_gain_targets")
    C.save_table(pd.DataFrame(rel), TAB, "r4g_a1_reliability")
    C.save_table(pd.DataFrame(a3_rows), TAB, "r4g_a3_index_agreement")
    S["A1_reliability"] = pd.DataFrame(rel).round(4).to_dict("records")
    A1 = pd.DataFrame(a1)
    S["A1_gain_auroc_ranges"] = {f"{sp} {c}": [round(A1[A1.split == sp][c].min(), 3), round(A1[A1.split == sp][c].max(), 3)]
                                 for sp in ("main", "fresh") for c in ("auroc_gplus_greedy", "auroc_gplus_majority8", "auroc_gain_gt_0.25", "auroc_necessity")}
    S["A3_index_agreement"] = pd.DataFrame(a3_rows).round(4).to_dict("records")

    # ---- A3: Table 4 with exact-index labels
    QPP = {s: pd.DataFrame(jlz(os.path.join(RP3, "qpp_scores", f"{s}_e5_scores.jsonl.gz"))).set_index("id") for s in ("main", "fresh")}
    FEATS = {"top-1 score": "top1", "SD of top-100": "std_top100"}
    QF = ["top1", "margin12", "mean_top10", "std_top10", "std_top100", "nqc_top100", "wig_top5", "wig_top10"]

    def relabel(df, split, model):
        d = df.copy()
        if os.environ.get("R4_A3_SELFTEST"):          # archived labels: must reproduce r3g_m3_qpp_gates
            return d
        ex = np.array([RD[(split, model)][i]["greedy_exact"]["cover"] for i in d.id])
        d["rag_cover"] = ex
        d["rag_acc"] = ex
        return d

    def orient_tau(x, df):
        g = df.rag_cover.values - df.a0g.values
        sg = 1.0 if np.corrcoef(x, g)[0, 1] >= 0 else -1.0
        return sg, pick_tau(sg * x, df.cb_cover.values, df.rag_cover.values, R.LAM)

    def single_gate(x_tr, tr, x_te=None):
        if x_te is not None:
            sg, tau = orient_tau(x_tr, tr)
            return sg * x_te > tau, sg * x_te
        dec, sc = np.zeros(len(tr), bool), np.zeros(len(tr))
        for a_, b_ in StratifiedKFold(5, shuffle=True, random_state=0).split(x_tr.reshape(-1, 1), tr.dataset.values):
            sg, tau = orient_tau(x_tr[a_], tr.iloc[a_])
            sc[b_] = sg * x_tr[b_]
            dec[b_] = sc[b_] > tau
        return dec, sc

    t4 = []
    for model in C.READERS:
        trm = relabel(fr[("main", model)], "main", model)
        fe_tr = FE[FE.model == model].set_index("id").loc[trm.id].reset_index()
        fe_tr["rag_acc"] = trm.rag_acc.values
        fe_tr["rag_cover"] = trm.rag_cover.values
        qt = QPP["main"].loc[trm.id]
        Xd_tr = build_X(fe_tr)["D"]
        Xq_tr = pd.concat([Xd_tr.reset_index(drop=True), qt[QF].reset_index(drop=True)], axis=1)
        for split in ("main", "fresh"):
            df = trm if split == "main" else relabel(fr[("fresh", model)], "fresh", model)
            ds = df.dataset.values
            q = QPP[split].loc[df.id]
            I = C.boot_idx(ds, B, seed=303)
            gates = {}
            for nm, col in FEATS.items():
                x = q[col].values.astype(float)
                gates[nm] = single_gate(x, df) if split == "main" else single_gate(qt[col].values.astype(float), trm, x)
            for k in ("lr", "hgb"):
                for feat, Xtr in (("D", Xd_tr), ("D + QPP", Xq_tr)):
                    if split == "main":
                        dec = R.cross_fit_gate(fe_tr, Xtr, "g", k)
                        sc = FR.fit_frozen(fe_tr, fe_tr, "g", k, X_tr=Xtr, X_te=Xtr)[0]
                    elif feat == "D":                # as the frozen Table 9 gates: main frame in file order
                        fo = FE[FE.model == model].reset_index(drop=True).copy()
                        ex_ = dict(zip(trm.id, trm.rag_acc))
                        fo["rag_acc"] = [ex_[i] for i in fo.id]
                        _, tau, sc = FR.fit_frozen(fo, df, "g", k)
                        dec = sc > tau
                    else:
                        Xte = pd.concat([build_X(df)["D"].reset_index(drop=True), q[QF].reset_index(drop=True)], axis=1)
                        _, tau, sc = FR.fit_frozen(fe_tr, df, "g", k, X_tr=Xtr, X_te=Xte[Xtr.columns])
                        dec = sc > tau
                    gates[f"Learned gain {k.upper()}, {feat}"] = (dec, sc)
            gates["Upper bound: gold in top 5"] = (q.gold_in_top5.values > 0, q.gold_in_top5.values.astype(float))
            U = df.n_correct.values <= 2
            F = (U & (df.rag_cover.values == 1)).astype(int)
            for nm, (dec, sc) in gates.items():
                ev = R.evaluate(dec, df)
                r = {"split": split, "reader": C.READER_NAME[model], "gate": nm, "labels": "exact-index a1",
                     "calls": C.macro(np.asarray(dec, float), ds), "acc": C.macro(ev["acc"], ds),
                     "auroc_gain_within": macro_auc(np.asarray(sc, float), R.gplus(df), ds), "auroc_F_vs_H_within_U": C.auroc(np.asarray(sc)[U], F[U])}
                for kk, lab in (("d_always", "d_vs_always"), ("d_rand_ds", "d_vs_matched_random")):
                    r[lab + "_pts"] = 100 * C.macro(ev[kk], ds)
                    lo, hi = C.q(C.boot_macro(ev[kk], ds, I))
                    r[lab + "_lo"], r[lab + "_hi"] = 100 * lo, 100 * hi
                t4.append(r)
        print("A3 table 4", model, flush=True)
    T4 = pd.DataFrame(t4)
    C.save_table(T4, TAB, "r4g_a3_table4_exact_labels")
    S["A3_table4_fresh"] = T4[T4.split == "fresh"][["reader", "gate", "calls", "acc", "d_vs_always_pts", "d_vs_always_lo", "d_vs_always_hi", "auroc_gain_within"]].round(3).to_dict("records")
    print("A1/A3 done", flush=True)

# ====================================================================== A2 (job 06)
cal = jlz(os.path.join(R4, "judge", "judge_calibration.jsonl.gz"))
sub = jlz(os.path.join(R4, "judge", "judge_subsample.jsonl.gz"))
if cal and sub:
    c = pd.DataFrame(cal)
    c["src"] = np.where(c.cal_id.str.startswith("MD"), "match disagreements", "harmful flips")
    rows = []
    for src, g in [("all", c)] + list(c.groupby("src")):
        jj = np.where(g.judge == "CORRECT", "CORRECT", "INCORRECT")
        rows.append({"rows": src, "n": len(g), "judge_unsure_share": float(np.mean(g.judge == "UNSURE")),
                     "agreement_judge_vs_humans": float(np.mean(jj == g.human)), "kappa_judge_vs_humans": kappa(jj, g.human),
                     "agreement_cover_vs_humans": float(np.mean(np.where(g.cover == 1, "CORRECT", "INCORRECT") == g.human)),
                     "agreement_wb_vs_humans": float(np.mean(np.where(g.wb == 1, "CORRECT", "INCORRECT") == g.human))})
    CAL = pd.DataFrame(rows)
    C.save_table(CAL, TAB, "r4g_a2_judge_calibration")
    S["A2_judge_calibration"] = CAL.round(4).to_dict("records")
    s = pd.DataFrame(sub)
    s["j"] = (s.judge == "CORRECT").astype(int)
    out, agree = [], []
    for model in C.READERS:
        df = fr[("main", model)].set_index("id")
        x = s[s.reader == model]
        ids = sorted(x.qid.unique())
        d = df.loc[ids].reset_index()
        ds = d.dataset.values
        piv = {sc: x.pivot_table(index="qid", columns="item", values=sc, aggfunc="first").loc[ids] for sc in ("cover", "wb", "j")}
        samp = [f"cb_sample_a{k}" for k in range(8)]
        lab = {}
        for sc, nm in (("cover", "cover"), ("wb", "whole-word"), ("j", "judge")):
            p = piv[sc]
            lab[nm] = {"necessity": (p[samp].sum(1).values < 6).astype(int),
                       "gain": ((p["a1"].values == 1) & (p["a0"].values == 0)).astype(int)}
            if "a1_exact" in p:
                lab[nm]["gain (exact index)"] = ((p["a1_exact"].values == 1) & (p["a0"].values == 0)).astype(int)
            for it in ("a0", "a1"):
                agree.append({"reader": C.READER_NAME[model], "item": it, "scoring": nm, "accuracy": float(p[it].mean()),
                              "agreement_with_judge": float(np.mean(p[it].values == piv["j"][it].values))})
        full = fr[("main", model)]
        allsig = signals("main", model, full)
        pos = full.reset_index(drop=True).reset_index().set_index("id").loc[ids, "index"].values
        for nm, sv in allsig.items():
            r = {"reader": C.READER_NAME[model], "signal": nm, "n": len(ids)}
            for lbn, L in lab.items():
                for tgt, y in L.items():
                    r[f"auroc_{tgt}__{lbn}"] = C.auroc(sv[pos], y)
            out.append(r)
    J = pd.DataFrame(out)
    C.save_table(J, TAB, "r4g_a2_judged_auroc")
    C.save_table(pd.DataFrame(agree), TAB, "r4g_a2_scoring_agreement")
    raw = J[~J.signal.str.startswith("Learned")]
    S["A2_judged_subsample"] = {c_: [round(raw[c_].min(), 3), round(raw[c_].max(), 3)] for c_ in J.columns if c_.startswith("auroc_")}
    print("A2 done", flush=True)

# ====================================================================== A4 (job 07)
arch = pd.read_csv(os.path.join(OUT, "tables", "r4_a4_agent_closed_book.csv")).set_index("agent") if os.path.exists(os.path.join(OUT, "tables", "r4_a4_agent_closed_book.csv")) else None
a4 = []
for f in sorted(os.listdir(os.path.join(R4, "agents_b0"))) if os.path.isdir(os.path.join(R4, "agents_b0")) else []:
    g = pd.DataFrame(jlz(os.path.join(R4, "agents_b0", f)))
    ag = g.agent.iloc[0]
    ds = g._dataset.values
    I = C.boot_idx(ds, B, seed=404)
    r = {"agent": ag, "n": len(g), "acc_b0_cover": C.macro(g.cover.values.astype(float), ds),
         "acc_b0_wb": C.macro(g.wb.values.astype(float), ds), "share_requested_search": float(np.mean(g.blocked > 0)),
         "share_forced_answer": float(np.mean(g.forced.astype(bool))), "max_calls": int(g.n_calls.max())}
    r["acc_b0_lo"], r["acc_b0_hi"] = C.q(C.boot_macro(g.cover.values.astype(float), ds, I))
    for d in C.DATASETS:
        r[f"acc_b0__{d}"] = float(g.cover.values[ds == d].mean()) if (ds == d).any() else np.nan
    if arch is not None and ag in arch.index:
        r["acc_plain_closed_book"] = arch.loc[ag, "cb_cover"]
        r["acc_with_search_e1"] = arch.loc[ag, "search_cover"]
        r["search_minus_b0_pts"] = 100 * (r["acc_with_search_e1"] - r["acc_b0_cover"])
    a4.append(r)
if a4:
    A4 = pd.DataFrame(a4)
    C.save_table(A4, TAB, "r4g_a4_agents_b0")
    S["A4_agents_b0"] = A4[[c_ for c_ in ("agent", "acc_b0_cover", "acc_b0_lo", "acc_b0_hi", "acc_plain_closed_book", "acc_with_search_e1", "share_requested_search", "share_forced_answer") if c_ in A4]].round(4).to_dict("records")
    print("A4 done", flush=True)

# ====================================================================== A5 (job 09 -> job 03 native arm)
nat = jlz(os.path.join(R4, "agent_controls", "r1searcher__native.jsonl.gz"))
if nat:
    base = jlz(os.path.join(R4, "agent_controls", "r1searcher__e5_baseline.jsonl.gz")) or jlz(os.path.join(RP3, "agent_controls", "r1searcher__e5_baseline.jsonl.gz"))
    own = labels(RUNS, "r1searcher-7b")
    rdr = labels(RUNS, "qwen2.5-7b-it")
    rows = []
    for arm, rr in (("shared E5 (re-run)", base), ("native BGE + KILT", nat)):
        g = pd.DataFrame(rr)
        ds = g._dataset.values
        srch = (g.n_calls.values > 0).astype(float)
        Ko = np.array([own[i]["label"] == "known" for i in g.id])
        Kr = np.array([rdr[i]["label"] == "known" for i in g.id])
        rows.append({"arm": arm, "n": len(g), "acc_cover": C.macro(g.cover.values.astype(float), ds), "calls": C.macro(g.n_calls.values.astype(float), ds),
                     "OSR_own_labels": C.macro_cond(srch * Ko, Ko, ds), "OSR_reader_labels": C.macro_cond(srch * Kr, Kr, ds)})
    C.save_table(pd.DataFrame(rows), TAB, "r4g_a5_native")
    S["A5_native_r1searcher"] = pd.DataFrame(rows).round(4).to_dict("records")

# ====================================================================== A6 (job 08)
sw = []
for model in C.READERS:
    mm, ff = jlz(os.path.join(R4, "sweep", f"{KEYS[model]}_main.jsonl.gz")), jlz(os.path.join(R4, "sweep", f"{KEYS[model]}_fresh.jsonl.gz"))
    if not (mm and ff):
        continue
    M = pd.DataFrame(mm)
    Fd = pd.DataFrame(ff)
    tm, tf = fr[("main", model)].set_index("id"), fr[("fresh", model)].set_index("id")
    Kf = labels(HELD, model)
    for meth, g in M.groupby("method"):
        ths = sorted(g.theta.unique())
        P = {t: g[g.theta == t].set_index("id").loc[tm.index] for t in ths}
        ds = tm.dataset.values
        for t in ths:
            sw.append({"reader": C.READER_NAME[model], "method": meth, "split": "main", "theta": t,
                       "acc": C.macro(P[t].cover.values, ds), "calls": C.macro(P[t].n_calls.values.astype(float), ds),
                       "U": C.macro(P[t].cover.values - 0.1 * P[t].n_calls.values, ds)})
        # 5-fold cross-fitted main estimate of the selection rule
        accv = np.zeros(len(tm))
        callv = np.zeros(len(tm))
        for a_, b_ in StratifiedKFold(5, shuffle=True, random_state=0).split(np.zeros(len(tm)), ds):
            u = {t: C.macro(P[t].cover.values[a_] - 0.1 * P[t].n_calls.values[a_], ds[a_]) for t in ths}
            tb = max(u, key=lambda t: (u[t], -t))
            accv[b_], callv[b_] = P[tb].cover.values[b_], P[tb].n_calls.values[b_]
        sw.append({"reader": C.READER_NAME[model], "method": meth, "split": "main, 5-fold cross-fitted selection", "theta": np.nan,
                   "acc": C.macro(accv, ds), "calls": C.macro(callv, ds), "U": C.macro(accv - 0.1 * callv, ds)})
        fg = Fd[Fd.method == meth].set_index("id").loc[tf.index]
        dsf = tf.dataset.values
        acc = fg.cover.values.astype(float)
        cb, rag = tf.cb_cover.values.astype(float), tf.rag_cover.values.astype(float)
        cr = {d: min(1.0, fg.n_calls.values[dsf == d].mean()) for d in C.DATASETS}
        rr = np.array([cr[d] for d in dsf])
        Kv = np.array([Kf[i]["label"] == "known" for i in tf.index])
        I = C.boot_idx(dsf, B, seed=606)
        r = {"reader": C.READER_NAME[model], "method": meth, "split": "fresh (frozen theta)", "theta": float(fg.theta.iloc[0]),
             "acc": C.macro(acc, dsf), "calls": C.macro(fg.n_calls.values.astype(float), dsf),
             "OSR": C.macro_cond((fg.n_calls.values > 0) * Kv, Kv, dsf)}
        for nm, ref in (("d_vs_always", rag), ("d_vs_matched_random", rr * rag + (1 - rr) * cb)):
            dd = acc - ref
            r[nm + "_pts"] = 100 * C.macro(dd, dsf)
            lo, hi = C.q(C.boot_macro(dd, dsf, I))
            r[nm + "_lo"], r[nm + "_hi"] = 100 * lo, 100 * hi
        sw.append(r)
if sw:
    SW = pd.DataFrame(sw)
    C.save_table(SW, TAB, "r4g_a6_sweep")
    S["A6_fresh"] = SW[SW.split.str.startswith("fresh")].round(4).to_dict("records")
    S["A6_main_crossfit"] = SW[SW.split.str.contains("cross")].round(4).to_dict("records")

C.jdump(S, SUMF)
print(json.dumps(S, indent=1, default=str)[:3000])
