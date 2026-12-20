#!/usr/bin/env python3
"""R2 figure refresh: Figures 2, 3, 6 and 8 of the manuscript (v4), redrawn from released tables (CPU only).

Okabe-Ito palette; each method family has its own colour and marker shape (learned gain gates diamonds, learned
necessity gates squares), so groups stay apart in greyscale; legends sit outside the data area; Figure 6 shows
reader-based methods and released agents in separate panels. 300-dpi PNG and PDF, 7.2 in (page) wide.

Sources: s3_main_metrics_with_ci.csv (reader policies), tables/m1_leaderboard_by_metric.csv (agents),
e1 reader features (random-gate band, 10 seeds per call rate), tables/m6_auroc_F_vs_H_within_U.csv (AUROC),
s4_reliability_bins.csv and s4_calibration_metrics.csv (reliability, ECE), raw G1 runs (abstention).

usage: python r2_figures.py OUT_DIR RAW_G1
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

OUT = sys.argv[1] if len(sys.argv) > 1 else "revision_outputs"
RAW1 = sys.argv[2] if len(sys.argv) > 2 else ".repro_work/gpu/raw_g1"
FIG = os.path.join(OUT, "figures", "r2_refreshed")
OI = {"black": "#000000", "orange": "#E69F00", "sky": "#56B4E9", "green": "#009E73", "yellow": "#F0E442",
      "blue": "#0072B2", "verm": "#D55E00", "purple": "#CC79A7", "grey": "#7F7F7F"}
W = 7.2
plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "legend.fontsize": 8,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False, "axes.spines.right": False,
                     "xtick.direction": "out", "ytick.direction": "out", "legend.frameon": False,
                     "axes.titlelocation": "left", "pdf.fonttype": 42, "ps.fonttype": 42,
                     "savefig.dpi": 300, "savefig.bbox": "tight", "savefig.pad_inches": 0.03})
S3 = lambda: pd.read_csv(os.path.join(OUT, "s3_main_metrics_with_ci.csv"))


def letter(ax, s, dx=-0.12, dy=1.04):
    ax.text(dx, dy, s, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom", ha="right")


def save(fig, name):
    os.makedirs(FIG, exist_ok=True)
    fig.savefig(os.path.join(FIG, name + ".png"))
    fig.savefig(os.path.join(FIG, name + ".pdf"), metadata={"CreationDate": None, "ModDate": None})


# ------------------------------------------------------------------ Figure 2
UNC = ["gate:verbal_conf", "gate:mean_logprob", "gate:min_prob", "gate:neg_entropy", "gate:no_need", "gate:consistency", "gate:probe"]
MULTI = ["ircot", "flare@0.3", "flare@0.5", "dragin_lite@1.0", "dragin_lite@1.5", "prompted_searchr1", "adaptive_rag(router)"]
AGENTS7 = ["HiPRAG", "ASearcher", "ReSearch", "R1-Searcher", "Search-R1", "StepSearch", "ZeroSearch"]


def random_band(model, seeds=10):
    fe = pd.read_csv(os.path.join(OUT, "frames", "e1_reader_features.csv.gz"), keep_default_na=False, na_values=[""])
    fe = fe[fe.model == model].reset_index(drop=True)
    ds, cb, rag = fe.dataset.values, fe.cb_acc.values, fe.rag_acc.values
    rates = np.linspace(0, 1, 41)
    out = np.zeros((seeds, len(rates)))
    for s in range(seeds):
        rng = np.random.default_rng(100 + s)
        for j, r in enumerate(rates):
            dec = np.zeros(len(fe), bool)
            for d in C.DATASETS:
                idx = np.where(ds == d)[0]
                dec[rng.choice(idx, int(round(r * len(idx))), replace=False)] = True
            out[s, j] = C.macro(np.where(dec, rag, cb), ds)
    return rates, out


def fig2():
    s3, L = S3(), pd.read_csv(os.path.join(OUT, "tables", "m1_leaderboard_by_metric.csv"))
    fig, axes = plt.subplots(1, 2, figsize=(W, 3.1))
    handles = {}
    for ax, model, lt in zip(axes, C.READERS, "ab"):
        s = s3[s3.model == model].set_index("policy")
        rates, band = random_band(model)
        handles["Random gate, matched call rate (10 seeds)"] = ax.fill_between(rates, band.min(0), band.max(0), color=OI["grey"], alpha=0.35, lw=0)
        ax.plot(rates, band.mean(0), color=OI["grey"], lw=1)
        groups = [("Uncertainty gates", UNC, OI["blue"], "o"),
                  ("Learned gates, necessity target", [p for p in s.index if p.startswith("learned:n:")], OI["green"], "s"),
                  ("Learned gates, gain target", [p for p in s.index if p.startswith("learned:g:")], OI["orange"], "D"),
                  ("Multi-step methods", MULTI, OI["purple"], "^")]
        for lab, pols, col, mk in groups:
            handles[lab] = ax.scatter(s.loc[pols, "calls"], s.loc[pols, "acc"], s=22, color=col, marker=mk, edgecolor="white", lw=0.4, zorder=3)
        if model == "qwen2.5-7b-it":
            a = L[L.method.isin(AGENTS7)]
            handles["RL search agents (own checkpoints)"] = ax.scatter(a.calls, a.acc_cover, s=34, color=OI["verm"], marker="P", edgecolor="white", lw=0.4, zorder=3)
            h = a[a.method == "HiPRAG"].iloc[0]
            ax.annotate("HiPRAG (sentence answers)", (h.calls, h.acc_cover), xytext=(h.calls + 0.25, h.acc_cover - 0.015),
                        fontsize=7, va="center", arrowprops=dict(arrowstyle="-", lw=0.5, color=OI["black"]))
        handles["Closed book"] = ax.scatter(0, s.loc["closed_book", "acc"], s=30, color=OI["black"], marker="v", zorder=4)
        handles["Always retrieve"] = ax.scatter(1, s.loc["single_rag", "acc"], s=60, color=OI["black"], marker="*", zorder=4)
        handles["Privileged oracle gate"] = ax.scatter(s.loc["gate:oracle", "calls"], s.loc["gate:oracle", "acc"], s=34, color=OI["sky"], marker="X", edgecolor=OI["black"], lw=0.4, zorder=4)
        ax.set_xlabel("Search calls per question")
        ax.set_ylabel("Accuracy (cover match)")
        ax.set_title(f"{C.READER_NAME[model]} reader")
        ax.grid(alpha=0.25, lw=0.5)
        ax.margins(x=0.04, y=0.06)
        letter(ax, lt, dx=-0.16)
    fig.legend(list(handles.values()), list(handles.keys()), loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=3,
               handletextpad=0.4, columnspacing=1.2)
    fig.subplots_adjust(wspace=0.3)
    return fig, "fig2_accuracy_vs_calls"


# ------------------------------------------------------------------ Figure 3
SIGNAME = [("Verbal confidence", "Verbalised confidence"), ("Need-search prompt", "'Need search?' probability"),
           ("Mean log-probability", "Mean token log-probability"), ("Minimum token probability", "Minimum token probability"),
           ("Entropy", "Negative entropy"), ("Self-consistency (8 samples)", "Self-consistency (8 samples)"),
           ("Linear probe", "Hidden-state probe"), ("Learned gate, necessity, GBT, D", "Learned gate, necessity target"),
           ("Learned gate, gain, GBT, D", "Learned gate, gain target")]


def fig3():
    au = pd.read_csv(os.path.join(OUT, "tables", "m6_auroc_F_vs_H_within_U.csv"))
    bins = pd.read_csv(os.path.join(OUT, "s4_reliability_bins.csv"))
    cal = pd.read_csv(os.path.join(OUT, "s4_calibration_metrics.csv"))
    fig = plt.figure(figsize=(7.05, 4.1))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.45, 1], hspace=0.55, wspace=0.62)
    ax = fig.add_subplot(gs[:, 0])
    y = np.arange(len(SIGNAME))[::-1]
    sty = {"qwen2.5-7b-it": (OI["blue"], "o", 0.13), "llama3.1-8b-it": (OI["verm"], "s", -0.13)}
    hs = []
    for model, (col, mk, off) in sty.items():
        a = au[au.reader == C.READER_NAME[model]].set_index("signal")
        nec = [a.loc[k, "auroc_necessity"] for k, _ in SIGNAME]
        gp = [a.loc[k, "auroc_gplus"] for k, _ in SIGNAME]
        short = "Qwen" if model.startswith("qwen") else "Llama"
        hs.append(ax.scatter(nec, y + off, color=col, marker=mk, s=26, label=f"{short}, necessity n(x)", zorder=3))
        hs.append(ax.scatter(gp, y + off, facecolor="white", edgecolor=col, marker=mk, s=26, lw=1.1, label=f"{short}, gain g+(x)", zorder=3))
    ax.axvline(0.5, color=OI["grey"], ls=":", lw=1)
    ax.set_yticks(y)
    ax.set_yticklabels([n for _, n in SIGNAME])
    ax.set_xlim(0.45, 1.0)
    ax.set_xlabel("AUROC")
    ax.set_title("Signals rank necessity, not gain")
    ax.grid(axis="x", alpha=0.25, lw=0.5)
    letter(ax, "a", dx=-0.02)
    ax.legend(handles=[hs[0], hs[2], hs[1], hs[3]], loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2, handletextpad=0.3)
    comp = [("verbal_conf", "Verbal confidence", OI["verm"], "o"), ("mean_logprob", "Mean log-probability", OI["orange"], "^"),
            ("learned:n:lr:D", "Learned gate (necessity, LR)", OI["green"], "s")]
    for i, (model, lt) in enumerate(zip(C.READERS, "bc")):
        axr = fig.add_subplot(gs[i, 1])
        axr.plot([0, 1], [0, 1], color=OI["grey"], ls=":", lw=1)
        cm = cal[(cal.model == model) & (cal.target == "n(x)=1[not K]")]
        eces = []
        for sc, nm, col, mk in comp:
            b = bins[(bins.model == model) & (bins.score == sc) & (bins.calib == "raw")]
            eces.append(cm[cm.score == sc].ece_uniform10_raw.iloc[0])
            axr.plot(b.mean_p, b.frac_pos, color=col, marker=mk, ms=3.5, lw=1.1, label=nm)
        axr.text(0.98, 0.04, "ECE\n" + "\n".join(f"{n} {e:.2f}" for n, e in zip(["verbal", "log-prob.", "learned"], eces)),
                 transform=axr.transAxes, ha="right", va="bottom", fontsize=7)
        axr.set_xlim(0, 1)
        axr.set_ylim(0, 1.02)
        axr.set_title(C.READER_NAME[model])
        axr.set_ylabel("Observed share")
        if i == 1:
            axr.set_xlabel("Predicted probability of 'not known'")
        axr.grid(alpha=0.25, lw=0.5)
        if i == 1:
            axr.legend(loc="upper center", bbox_to_anchor=(0.45, -0.38), handlelength=1.6, ncol=1)
        letter(axr, lt, dx=-0.22)
    return fig, "fig3_signal_discrimination_calibration"


# ------------------------------------------------------------------ Figure 6
READ6 = [("closed_book", "Closed book"), ("single_rag", "Always retrieve"), ("ircot", "IRCoT"), ("flare@0.5", "FLARE"),
         ("dragin_lite@1.0", "DRAGIN-lite"), ("prompted_searchr1", "Prompted agent"), ("adaptive_rag(router)", "Adaptive-RAG router"),
         ("gate:verbal_conf", "Verbal-confidence gate"), ("gate:consistency", "Consistency gate"),
         ("learned:g:hgb:D", "Learned gate, gain (pre-spec.)"), ("learned:n:lr:D", "Learned gate, necessity"),
         ("gate:oracle", "Privileged oracle")]
AG6 = AGENTS7 + ["Self-RAG"]


def fig6():
    s = S3()
    s = s[s.model == "qwen2.5-7b-it"].set_index("policy")
    L = pd.read_csv(os.path.join(OUT, "tables", "m1_leaderboard_by_metric.csv")).set_index("method")
    rd = pd.DataFrame({"name": [n for _, n in READ6], "osr": [s.loc[p, "osr"] for p, _ in READ6],
                       "usr": [s.loc[p, "usr"] for p, _ in READ6], "rh": [s.loc[p, "rh"] for p, _ in READ6]})
    ag = pd.DataFrame({"name": [a if a != "Self-RAG" else "Self-RAG (Llama-2-7B)" for a in AG6], "osr": [L.loc[a, "osr"] for a in AG6],
                       "usr": [L.loc[a, "usr"] for a in AG6], "rh": [L.loc[a, "rh_cover"] for a in AG6]})
    fig = plt.figure(figsize=(6.75, 5.6))
    gs = fig.add_gridspec(2, 2, height_ratios=[len(rd), len(ag)], width_ratios=[1.25, 1], hspace=0.32, wspace=0.06)
    hs = None
    for row, (df, title, barcol) in enumerate([(rd, "Reader-based methods (Qwen2.5-7B-Instruct reader; reader labels)", OI["green"]),
                                              (ag, "Released RL agents and Self-RAG (each agent's own labels)", OI["purple"])]):
        y = np.arange(len(df))[::-1]
        a = fig.add_subplot(gs[row, 0])
        b = fig.add_subplot(gs[row, 1], sharey=a)
        for yy in y:
            a.plot([0, 1], [yy, yy], color="#DDDDDD", lw=0.8, zorder=1)
        h1 = a.scatter(df.osr, y, color=OI["blue"], marker="o", s=26, zorder=3, label="Over-search rate (OSR)")
        h2 = a.scatter(df.usr, y, color=OI["verm"], marker="D", s=22, zorder=3, label="Under-search rate (USR)")
        hs = hs or [h1, h2]
        a.set_yticks(y)
        a.set_yticklabels(df.name)
        a.set_xlim(-0.04, 1.04)
        a.set_ylim(-0.7, len(df) - 0.3)
        a.set_title(title, loc="left", x=-0.55)
        b.barh(y, df.rh, color=barcol, height=0.6, hatch=None if row == 0 else "//", edgecolor="white", lw=0.3)
        for yy, v in zip(y, df.rh):
            b.text(v + 0.004, yy, f"{v:.2f}", va="center", fontsize=7)
        b.set_xlim(0, 0.37)
        b.tick_params(axis="y", left=False, labelleft=False)
        for ax_ in (a, b):
            ax_.grid(axis="x", alpha=0.25, lw=0.5)
        if row == 1:
            a.set_xlabel("Rate")
            b.set_xlabel("Realised harm RH")
        letter(a, ["a", "c"][row], dx=-0.57)
        letter(b, ["b", "d"][row], dx=-0.02)
    fig.legend(hs, [h.get_label() for h in hs], loc="upper center", bbox_to_anchor=(0.36, 0.035), ncol=2)
    return fig, "fig6_over_under_search_and_harm"


# ------------------------------------------------------------------ Figure 8
POL8 = [("Single retrieval", "qwen2.5-7b-it", "e5", "single_rag", "reader"), ("IRCoT", "qwen2.5-7b-it", "e5", "ircot", "reader"),
        ("FLARE", "qwen2.5-7b-it", "e5", "flare_at_0.5", "reader"), ("Prompted agent", "qwen2.5-7b-it", "e5", "prompted_searchr1", "reader"),
        ("R1-Searcher", "r1searcher-7b", "e5", "r1searcher", "agent"), ("ReSearch", "research-7b", "e5", "research", "agent"),
        ("Search-R1", "searchr1-7b", "e5", "searchr1", "agent"), ("StepSearch", "stepsearch-7b", "e5", "stepsearch", "agent")]


def abstention_table():
    rows = []
    for name, m, ret, meth, kind in POL8:
        o = {arm: pd.read_json(os.path.join(RAW1, "e5_abst2x2", m, ret, "oversearchqa", meth + suf + ".jsonl"), lines=True).set_index("id")
             for arm, suf in [("without", ""), ("with", "_abst")]}
        ids = o["without"].index
        y = np.array([bool(x.get("should_abstain")) for x in o["without"]._meta])
        for arm, df in o.items():
            ab = df.loc[ids].abstained.astype(bool).values
            rows.append({"method": name, "kind": kind, "instruction": arm, "abstain_answerable": ab[~y].mean(),
                         "abstain_unanswerable": ab[y].mean(), "unanswerable_share_of_answered": (y & ~ab).sum() / (~ab).sum(),
                         "coverage": (~ab).mean(), "n": len(ids), "n_unanswerable": int(y.sum())})
    return pd.DataFrame(rows)


def fig8():
    T = abstention_table()
    g1 = pd.read_csv(os.path.join(OUT, "gpu_v6_check", "g1_recomputed.csv")).set_index("method")
    for name, key in [("Single retrieval", "Always retrieve, 1 call (Qwen)"), ("IRCoT", "IRCoT (Qwen)"), ("Search-R1", "Search-R1")]:
        w = T[(T.method == name) & (T.instruction == "with")].iloc[0]
        assert abs(w.abstain_unanswerable - g1.loc[key, "abst_recall_with"]) < 1e-12
    fig, (a, b) = plt.subplots(1, 2, figsize=(W, 3.3), gridspec_kw={"width_ratios": [1, 1.05], "wspace": 0.75})
    col = {"reader": OI["blue"], "agent": OI["verm"]}
    mk = {"reader": "o", "agent": "s"}
    # label positions (offset points, alignment); FLARE and R1-Searcher get leaders to clear the arrows
    off = {"Single retrieval": ((6, 4), "left", False), "IRCoT": ((6, -7), "left", False), "FLARE": ((30, -30), "left", True),
           "Prompted agent": ((-7, 0), "right", False), "R1-Searcher": ((-30, -25), "right", True), "ReSearch": ((-7, 0), "right", False),
           "Search-R1": ((-7, 0), "right", False), "StepSearch": ((-7, 0), "right", False)}
    for name, *_ , kind in POL8:
        wo = T[(T.method == name) & (T.instruction == "without")].iloc[0]
        w = T[(T.method == name) & (T.instruction == "with")].iloc[0]
        a.annotate("", (w.abstain_answerable, w.abstain_unanswerable), (wo.abstain_answerable, wo.abstain_unanswerable),
                   arrowprops=dict(arrowstyle="-|>", color=col[kind], alpha=0.45, lw=0.9, shrinkA=2, shrinkB=3))
        a.scatter(wo.abstain_answerable, wo.abstain_unanswerable, facecolor="white", edgecolor=col[kind], marker=mk[kind], s=18, lw=1, zorder=3)
        a.scatter(w.abstain_answerable, w.abstain_unanswerable, color=col[kind], marker=mk[kind], s=26, zorder=4)
        (dx, dy), ha, lead = off[name]
        a.annotate(name, (w.abstain_answerable, w.abstain_unanswerable), xytext=(dx, dy), textcoords="offset points",
                   fontsize=7, color=col[kind], va="center", ha=ha,
                   arrowprops=dict(arrowstyle="-", lw=0.5, color=col[kind], shrinkA=0, shrinkB=3) if lead else None)
    a.plot([0, 0.36], [0, 0.36], color=OI["grey"], ls=":", lw=1)
    a.text(0.185, 0.245, "no discrimination", fontsize=7, color=OI["grey"], ha="left", va="bottom", rotation=45,
           rotation_mode="anchor", transform_rotates_text=True)
    a.set_xlim(-0.2, 0.36)
    a.set_xticks([0, 0.1, 0.2, 0.3])
    a.set_ylim(-0.02, 0.75)
    a.set_xlabel("Abstains on answerable questions")
    a.set_ylabel("Abstains on unanswerable questions")
    a.set_title("Abstention without (open) and with (filled) instruction")
    a.grid(alpha=0.25, lw=0.5)
    letter(a, "a", dx=-0.17)
    W8 = T[T.instruction == "with"].sort_values("unanswerable_share_of_answered").reset_index(drop=True)
    y = np.arange(len(W8))
    b.barh(y, W8.unanswerable_share_of_answered, color=[col[k] for k in W8.kind], height=0.6,
           hatch=["//" if k == "agent" else None for k in W8.kind], edgecolor="white", lw=0.3)
    for yy, r in zip(y, W8.itertuples()):
        b.text(r.unanswerable_share_of_answered + 0.008, yy, f"{r.unanswerable_share_of_answered:.2f} (coverage {r.coverage:.2f})", va="center",
               fontsize=7, zorder=4, bbox=dict(facecolor="white", edgecolor="none", pad=0.6))
    b.axvline(0.5, color=OI["grey"], ls=":", lw=1)
    b.set_yticks(y)
    b.set_yticklabels(W8.method)
    b.set_xlim(0, 0.78)
    b.set_xlabel("Unanswerable share of answered questions\n(dotted line: half of the test set is unanswerable)")
    b.set_title("What each system still answers (with instruction)")
    b.grid(axis="x", alpha=0.25, lw=0.5)
    letter(b, "b", dx=-0.02)
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    hs = [Line2D([], [], color=OI["blue"], marker="o", ls="", label="Reader-based policies (Qwen)"),
          Line2D([], [], color=OI["verm"], marker="s", ls="", label="RL agents"),
          Patch(facecolor=OI["verm"], hatch="//", edgecolor="white", label="RL agents (bars)")]
    a.legend(handles=hs[:2], loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, handletextpad=0.3, columnspacing=1.0)
    return fig, "fig8_abstention", T


if __name__ == "__main__":
    for f in (fig2, fig3, fig6):
        fig, name = f()
        save(fig, name)
        plt.close(fig)
    fig, name, T = fig8()
    save(fig, name)
    C.save_table(T, os.path.join(OUT, "tables"), "r2_fig8_abstention_points")
    print("saved", sorted(os.listdir(FIG)))
