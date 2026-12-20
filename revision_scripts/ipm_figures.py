#!/usr/bin/env python3
"""Figures for M2/M3 and M7 from the saved tables (300-dpi PNG + PDF in revision_outputs/figures/).

usage: python ipm_figures.py OUT_DIR
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

OUT = sys.argv[1]
TAB, FIG = os.path.join(OUT, "tables"), os.path.join(OUT, "figures")
os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "legend.fontsize": 8, "xtick.labelsize": 7,
                     "ytick.labelsize": 7, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42,
                     "axes.titlelocation": "left", "legend.frameon": False})


def save(fig, name):
    fig.savefig(os.path.join(FIG, name + ".png"), dpi=300, bbox_inches="tight")
    fig.savefig(os.path.join(FIG, name + ".pdf"), bbox_inches="tight", metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


# ------------------------------------------------------------------ M2: operating points on the E4 questions
P = pd.read_csv(os.path.join(TAB, "m2_operating_points_e4_questions.csv"))
base = {"IRCoT (Qwen reader)": ("#4d4d4d", "s", "-"), "Prompted agent (Qwen reader)": ("#4d4d4d", "^", "--"),
        "Adaptive-RAG (Qwen reader)": ("#4d4d4d", "D", "")}
agents = [p for p in P.policy.unique() if p not in base]
acol = dict(zip(agents, ["#1b6ca8", "#e08a1e", "#3a9a5b", "#b8433a", "#7b5ea7", "#8c6d3f", "#d1689e"]))
fig, ax = plt.subplots(figsize=(5.2, 3.8))
mk_ag = dict(zip(agents, ["o", "v", "P", "X", "h", "<", ">"]))
for pol in list(base) + agents:
    g = P[P.policy == pol].sort_values("calls")
    two_point = pol not in base and len(g) == 2
    col, mk, ls = base.get(pol, (acol.get(pol), mk_ag.get(pol, "o"), ":" if two_point else "-"))
    lab = pol.replace(" (Qwen reader)", " (Qwen reader)") + (" (2 points)" if two_point else "")
    ax.plot(g.calls, g.acc_cover, ls or "none", marker=mk, color=col, lw=1.2 if pol in base else 1.4, ms=4.5,
            mfc="white" if pol in base else col, label=lab)
ax.set_xlabel("Mean search calls (caps 0, 1, 2, 4 and uncapped)")
ax.set_ylabel("Accuracy (cover match)")
ax.set_title("Agents vs multi-call baselines, same 1,500 questions")
ax.margins(0.04)
ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=7)
save(fig, "m2_operating_points_matched_calls")

# ------------------------------------------------------------------ M3: in-domain vs out-of-domain
S = pd.read_csv(os.path.join(TAB, "m3_in_domain_vs_ood.csv"))
S = S[(S.metric == "cover") & (~S.policy.str.contains("Always retrieve"))].reset_index(drop=True)
fig, ax = plt.subplots(figsize=(7.2, 3.2))
y = np.arange(len(S))[::-1]
ax.axvline(0, color="#6B6B6B", lw=0.6)
ax.scatter(S.d_vs_always_id_pts, y + 0.12, marker="o", color="#1b6ca8", s=18, label="In-domain (NQ, HotpotQA)", zorder=3)
ax.scatter(S.d_vs_always_ood_pts, y - 0.12, marker="s", facecolor="white", edgecolor="#b8433a", s=18,
           label="Out-of-domain (TriviaQA, PopQA, 2Wiki, MuSiQue)", zorder=3)
for yi, a, b in zip(y, S.d_vs_always_id_pts, S.d_vs_always_ood_pts):
    ax.plot([a, b], [yi + 0.12, yi - 0.12], color="#bbbbbb", lw=0.8, zorder=1)
ax.set_yticks(y)
ax.set_yticklabels(S.policy.str.replace("Qwen reader: ", "Qwen: "))
ax.set_xlabel("Accuracy minus Qwen always-retrieve on the same split (points, cover match)")
ax.set_title("Each agent's lead over always-retrieve is at least as large out of domain as in domain")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, fontsize=7)
ax.margins(x=0.06, y=0.04)
save(fig, "m3_in_domain_vs_ood")

# ------------------------------------------------------------------ M7: fresh-question controls with three interval types
T9 = pd.read_csv(os.path.join(TAB, "m7_table9_fresh_controls_and_intervals.csv"))
fig, axes = plt.subplots(1, 2, figsize=(7.2, 4.6), sharex=True, sharey=True)
for ax, rd in zip(axes, ["Qwen2.5-7B-Instruct", "Llama-3.1-8B-Instruct"]):
    g = T9[T9.reader == rd].reset_index(drop=True)
    y = np.arange(len(g))[::-1]
    ax.axvline(0, color="#6B6B6B", lw=0.6)
    ax.axvspan(-2, 2, color="#eeeeee", zorder=0)
    ax.hlines(y + 0.22, g.d_vs_always_qboot_lo, g.d_vs_always_qboot_hi, color="#1b6ca8", lw=1.4, label="question bootstrap")
    if "d_vs_always_pipeline_lo" in g:
        ax.hlines(y, g.d_vs_always_pipeline_lo, g.d_vs_always_pipeline_hi, color="#e08a1e", lw=1.4,
                  label=f"full-pipeline bootstrap (refit, B = {int(g.pipeline_B.iloc[0])})")
    ax.hlines(y - 0.22, g.d_vs_always_cluster_lo, g.d_vs_always_cluster_hi, color="#7b5ea7", lw=1.4, label="dataset-cluster bootstrap")
    ax.scatter(g.d_vs_always_pts, y, color="black", s=12, zorder=3)
    ax.set_yticks(y)
    lab = g.gate.str.replace(" (pre-specified)", "‡").str.replace(" + rate-targeting (own CV rate)", ", rate: own CV") \
        .str.replace(" + rate-targeting (Table 8 CV rate)", ", rate: Table 8").str.replace("Dataset-ID only", "Dataset ID only")
    ax.set_yticklabels(lab)
    ax.set_title(rd.replace("-Instruct", ""))
    ax.tick_params(axis="y", length=0)
fig.subplots_adjust(left=0.29, right=0.99, wspace=0.06, bottom=0.2, top=0.93)
fig.supxlabel("Fresh questions: accuracy minus always-retrieve (points); grey band: within ±2 points", fontsize=9, x=0.64, y=0.08)
axes[0].legend(loc="upper center", bbox_to_anchor=(1.03, -0.16), ncol=3, fontsize=7)
save(fig, "m7_fresh_controls_intervals")
print("figures written to", FIG)
