#!/usr/bin/env python3
"""M4/M5: utility grid with confident error, token cost, and the exact Remark 1 waterfall.

Utility   U(lambda, mu) = Acc - lambda * calls - mu * CE, with CE = P[answered (not abstained) and wrong]
          ("confident error": any non-abstained wrong answer), lambda in {0, .01, .05, .1, .2}, mu in {0, .25, .5, 1, 2}.
          Macro over the six datasets (500 questions each), cover match (primary) and word-boundary match.
Tokens    mean prompt+generated tokens per question and tokens per correct answer (macro over datasets).
Remark 1  Acc = P[K](1 - RH) + P[F] P[S=1|F] p1F + eps, eps = -P[K,S=0,wrong] + P[F,S=0,correct] + P[H,correct] + P[A,correct],
          with p1F = P[correct | F, S=1] (for a single-call gate, the single-call accuracy on F). Computed per dataset and
          macro-averaged; the identity is asserted to floating-point precision for every policy.

usage: python ipm_m4_m5_utility.py RUNS OUT_DIR
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ipm_common as C  # noqa: E402

RUNS, OUT = sys.argv[1:3]
TAB, FIG = os.path.join(OUT, "tables"), os.path.join(OUT, "figures")
os.makedirs(FIG, exist_ok=True)
LAMS = [0, 0.01, 0.05, 0.1, 0.2]
MUS = [0, 0.25, 0.5, 1.0, 2.0]

A, FE, LG = C.load_main_frames(OUT)
gold = C.gold_map(RUNS)
A = C.add_scores(A, gold)


def rows(model, pol):
    return A[(A.model == model) & (A.policy == pol)].sort_values(["dataset", "id"]).reset_index(drop=True)


def random_rows(model):
    cb, rag, ml = rows(model, "closed_book"), rows(model, "single_rag"), rows(model, "gate:mean_logprob")
    r = cb.dataset.map(ml.groupby("dataset").searched.mean()).values
    g = cb.copy()
    for c in ["cover", "wb", "tokens"]:
        g[c] = r * rag[c].values + (1 - r) * cb[c].values
    # expected confident error of the mixture, per metric
    for m in ["cover", "wb"]:
        g[f"ce_{m}"] = r * ((1 - rag.abstained.values) * (1 - rag[m].values)) + (1 - r) * ((1 - cb.abstained.values) * (1 - cb[m].values))
    g["calls"] = g["searched"] = r
    return g


blocks = [(m, p, n) for m in C.READERS for p, n in C.READER_POLICIES.items()] + \
         [(a, C.AGENT_POLICY[a], C.AGENT_NAME[a]) for a in C.AGENT_POLICY]
grid, tok = [], []
for model, pol, name in blocks:
    g = random_rows(model) if pol.startswith("random@") else rows(model, pol)
    ds = g.dataset.values
    block = C.READER_NAME.get(model, "Released agent")
    for m in ["cover", "wb"]:
        ce = g[f"ce_{m}"].values if f"ce_{m}" in g else (1 - g.abstained.values) * (1 - g[m].values)
        acc, calls = C.macro(g[m], ds), C.macro(g.calls, ds)
        cem = C.macro(ce, ds)
        for lam in LAMS:
            for mu in MUS:
                grid.append({"block": block, "model": model, "method": name, "metric": m, "lambda": lam, "mu": mu,
                             "acc": acc, "calls": calls, "confident_error": cem, "abstain_rate": C.macro(g.abstained, ds)
                             if "abstained" in g else np.nan, "utility": acc - lam * calls - mu * cem})
    tok.append({"block": block, "method": name, "calls": C.macro(g.calls, ds), "tokens_mean": C.macro(g.tokens, ds),
                "tokens_per_correct_cover": float(np.mean([g.tokens.values[ds == d].sum() / max(g.cover.values[ds == d].sum(), 1e-9)
                                                           for d in C.DATASETS])),
                "tokens_per_correct_wb": float(np.mean([g.tokens.values[ds == d].sum() / max(g.wb.values[ds == d].sum(), 1e-9)
                                                        for d in C.DATASETS])),
                "acc_cover": C.macro(g.cover, ds)})
G = pd.DataFrame(grid)
G["rank_in_block"] = G.groupby(["block", "metric", "lambda", "mu"]).utility.rank(ascending=False, method="min")
C.save_table(G, TAB, "m4_utility_grid_lambda_mu")
TOK = pd.DataFrame(tok)
C.save_table(TOK, TAB, "m4_token_cost")
best = (G[G.method != "Oracle gate [privileged ceiling]"].sort_values("utility", ascending=False)
        .groupby(["block", "metric", "lambda", "mu"]).head(1)[["block", "metric", "lambda", "mu", "method", "utility"]])
C.save_table(best.sort_values(["block", "metric", "lambda", "mu"]), TAB, "m4_best_non_oracle_policy_per_cell")


# ------------------------------------------------------------------ Remark 1 waterfall
def decompose(g):
    """Per-dataset terms of Remark 1, macro-averaged. g has cover (correct), searched, label, a1 (reader single call)."""
    out = []
    for d in C.DATASETS:
        x = g[g.dataset == d]
        n = len(x)
        corr, S = x.cover.values == 1, x.searched.values == 1
        lab = x.label.values
        K, A_, U = lab == "K", lab == "A", lab == "U"
        F, H = U & (x.a1.values == 1), U & (x.a1.values == 0)
        PK = K.mean()
        RH = (K & S & ~corr).sum() / max(K.sum(), 1)
        PF = F.mean()
        PSF = (F & S).sum() / F.sum() if F.any() else 0.0
        p1F = (F & S & corr).sum() / (F & S).sum() if (F & S).any() else 0.0
        t = {"P[K](1-RH)": PK * (1 - RH), "P[F]P[S=1|F]p1F": PF * PSF * p1F,
             "-P[K,S=0,wrong]": -(K & ~S & ~corr).mean(), "+P[F,S=0,correct]": (F & ~S & corr).mean(),
             "+P[H,correct]": (H & corr).mean(), "+P[A,correct]": (A_ & corr).mean(), "acc": corr.mean(),
             "P[K]": PK, "RH": RH, "P[F]": PF, "P[S=1|F]": PSF, "p1F": p1F, "P[H]": H.mean(), "P[A]": A_.mean()}
        s = sum(t[k] for k in ["P[K](1-RH)", "P[F]P[S=1|F]p1F", "-P[K,S=0,wrong]", "+P[F,S=0,correct]", "+P[H,correct]", "+P[A,correct]"])
        assert abs(s - t["acc"]) < 1e-12, (d, s, t["acc"])
        out.append(t)
    return {k: float(np.mean([o[k] for o in out])) for k in out[0]}


WPOL = [("closed_book", "Closed book"), ("single_rag", "Always retrieve"), ("learned:g:hgb:D", "Learned gate:\ngain, GBT (pre-spec.)"),
        ("learned:n:lr:D", "Learned gate:\nnecessity, LR"), ("gate:oracle", "Privileged oracle")]
wf = []
for model in C.READERS:
    for pol, name in WPOL:
        g = rows(model, pol)
        assert g.a1.notna().all() and (g.label != "?").all()
        d = decompose(g)
        wf.append({"reader": C.READER_NAME[model], "policy": name.replace("\n", " "), **d,
                   "eps": d["-P[K,S=0,wrong]"] + d["+P[F,S=0,correct]"] + d["+P[H,correct]"] + d["+P[A,correct]"]})
WF = pd.DataFrame(wf)
WF["identity_residual"] = WF["P[K](1-RH)"] + WF["P[F]P[S=1|F]p1F"] + WF["eps"] - WF["acc"]
assert WF.identity_residual.abs().max() < 1e-12
C.save_table(WF, TAB, "m5_remark1_waterfall")

# ------------------------------------------------------------------ figures (plain matplotlib, 300-dpi PNG + PDF)
plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "legend.fontsize": 8, "xtick.labelsize": 7,
                     "ytick.labelsize": 7, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42,
                     "axes.titlelocation": "left", "legend.frameon": False})
TERMS = ["P[K](1-RH)", "P[F]P[S=1|F]p1F", "-P[K,S=0,wrong]", "+P[F,S=0,correct]", "+P[H,correct]", "+P[A,correct]"]
TLAB = ["Known, kept\nP[K](1-RH)", "Fixed by search\nP[F]P[S|F]p̄₁ᶠ", "Known, not\nsearched, wrong", "Fixable, not\nsearched, right",
        "Hopeless,\nright", "Ambiguous,\nright"]
COLS = ["#3b6ea8", "#5c9e4f", "#b5543c", "#8c7ab8", "#9a9a9a", "#c7a24a"]
fig, axes = plt.subplots(2, 1, figsize=(7.2, 6.0), sharex=True)
for ax, model in zip(axes, C.READERS):
    sub = WF[WF.reader == C.READER_NAME[model]].reset_index(drop=True)
    x = np.arange(len(sub))
    w = 0.12
    for k, (t, lab, col) in enumerate(zip(TERMS, TLAB, COLS)):
        ax.bar(x + (k - 2.5) * w, sub[t], w, color=col, label=lab.replace("\n", " "), edgecolor="white", linewidth=0.3)
    ax.scatter(x + 3.6 * w, sub.acc, marker="D", s=22, color="black", zorder=3, label="Accuracy (sum of terms)")
    for xi, a in zip(x, sub.acc):
        ax.text(xi + 3.6 * w, a + 0.012, f"{a:.3f}", ha="center", va="bottom", fontsize=7)
    ax.axhline(0, color="#6B6B6B", lw=0.6)
    ax.set_ylabel("Share of questions (macro)")
    ax.set_title(f"{C.READER_NAME[model]}: where accuracy comes from (Remark 1, exact)")
    ax.set_ylim(min(-0.02, sub[TERMS].values.min() - 0.01), max(0.5, sub.acc.max() + 0.06))
axes[1].set_xticks(np.arange(len(WPOL)))
axes[1].set_xticklabels([n for _, n in WPOL], rotation=0)
axes[0].legend(ncol=4, loc="upper left", bbox_to_anchor=(0, 1.42), fontsize=7)
fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(os.path.join(FIG, f"m5_remark1_waterfall.{ext}"), dpi=300, bbox_inches="tight",
                **({"metadata": {"CreationDate": None, "ModDate": None}} if ext == "pdf" else {}))
plt.close(fig)

# utility heatmap: utility of the best non-oracle policy minus always-retrieve, per (lambda, mu), cover match
fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.2))
for ax, model in zip(axes, C.READERS):
    blk = C.READER_NAME[model]
    sub = G[(G.block == blk) & (G.metric == "cover")]
    M = np.zeros((len(MUS), len(LAMS)))
    names = [[""] * len(LAMS) for _ in MUS]
    for i, mu in enumerate(MUS):
        for j, lam in enumerate(LAMS):
            c = sub[(sub["lambda"] == lam) & (sub.mu == mu)]
            ar = c[c.method == "Always retrieve (1 call)"].utility.iloc[0]
            nb = c[c.method != "Oracle gate [privileged ceiling]"].sort_values("utility", ascending=False).iloc[0]
            M[i, j] = 100 * (nb.utility - ar)
            names[i][j] = nb.method
    vmax = max(1, np.abs(M).max())
    im = ax.imshow(M, cmap="Blues", vmin=0, vmax=vmax, origin="lower", aspect="auto")
    short = {"Closed book": "CB", "Always retrieve (1 call)": "AR", "IRCoT": "IRCoT", "Adaptive-RAG router": "A-RAG",
             "Prompted agent": "Prompt", "Learned gate, necessity, LR, D": "L-nec", "Learned gate, gain, GBT, D (pre-specified)": "L-gain",
             "Mean-logprob gate": "logp", "Verbal-confidence gate": "verbal", "Self-consistency gate": "SC", "Probe gate": "probe"}
    for i in range(len(MUS)):
        for j in range(len(LAMS)):
            ax.text(j, i, f"{short.get(names[i][j], names[i][j][:6])}\n+{M[i, j]:.1f}", ha="center", va="center", fontsize=7,
                    color="white" if M[i, j] > 0.6 * vmax else "black")
    ax.set_xticks(range(len(LAMS)))
    ax.set_xticklabels([str(l) for l in LAMS])
    ax.set_yticks(range(len(MUS)))
    ax.set_yticklabels([str(m) for m in MUS])
    ax.set_xlabel("Price per call λ")
    ax.set_ylabel("Price per confident error μ")
    ax.set_title(f"{blk.split('-Instruct')[0]}: best policy, utility over AR (pts)")
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cb.ax.tick_params(labelsize=7)
fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(os.path.join(FIG, f"m4_utility_grid_best_policy.{ext}"), dpi=300, bbox_inches="tight",
                **({"metadata": {"CreationDate": None, "ModDate": None}} if ext == "pdf" else {}))
plt.close(fig)

C.jdump({"utility_grid_best_non_oracle": best.round(4).to_dict("records"), "token_cost": TOK.round(2).to_dict("records"),
         "remark1_waterfall": WF.round(5).to_dict("records")}, os.path.join(OUT, "m4_m5_summary.json"))
print(best[best.metric == "cover"].to_string())
print(TOK.round(1).to_string())
print(WF[["reader", "policy", "acc"] + TERMS + ["identity_residual"]].round(4).to_string())
