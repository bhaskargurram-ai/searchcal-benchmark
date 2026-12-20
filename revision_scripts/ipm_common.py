"""Shared loaders and scorers for the IP&M CPU revision analyses (M1-M8, M12).

Everything is computed from released files; no model is run.

Inputs
  RUNS    unpacked raw_e1_e3_e4_runs.tar.xz (folder holding e1/, e4/, labels/, ...)
  HELDOUT unpacked raw_g6_heldout.tgz, the inner heldout/ folder (fresh questions)
  OUT     revision_outputs/ (frames/, s2_learned_gate_oof.pkl written by ./reproduce.sh)

Metrics (all on SQuAD-normalised text, wts.utils.normalize_answer):
  cover : a normalised gold alias is a substring of the normalised answer (the paper's primary metric)
  wb    : a normalised gold alias occurs in the normalised answer between word boundaries (\\b...\\b)
  em    : the normalised answer equals a normalised gold alias
  f1    : best token-level F1 against the gold aliases
"""
from __future__ import annotations

import json
import os
import re
import string
import sys
from collections import Counter

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from searchcal_lib import DATASETS, MULTI, SINGLE, label_of  # noqa: E402

METRICS = ["cover", "wb", "em", "f1"]
IN_DOMAIN = ["nq", "hotpotqa"]          # training sets of the released RL search agents
OOD = ["triviaqa", "popqa", "2wiki", "musique"]
READERS = ["qwen2.5-7b-it", "llama3.1-8b-it"]
AGENTS = ["hiprag-7b", "asearcher-7b", "research-7b", "r1searcher-7b", "searchr1-7b", "stepsearch-7b", "zerosearch-7b"]
AGENT_NAME = {"hiprag-7b": "HiPRAG", "asearcher-7b": "ASearcher", "research-7b": "ReSearch", "r1searcher-7b": "R1-Searcher",
              "searchr1-7b": "Search-R1", "stepsearch-7b": "StepSearch", "zerosearch-7b": "ZeroSearch", "selfrag-7b": "Self-RAG"}
READER_NAME = {"qwen2.5-7b-it": "Qwen2.5-7B-Instruct", "llama3.1-8b-it": "Llama-3.1-8B-Instruct"}
# the 25 methods of the leaderboard: 17 reader policies (per reader) + 7 RL agents + Self-RAG
READER_POLICIES = {
    "closed_book": "Closed book", "single_rag": "Always retrieve (1 call)", "ircot": "IRCoT", "flare@0.5": "FLARE",
    "flare@0.3": "FLARE (0.3)", "dragin_lite@1.0": "DRAGIN-lite", "dragin_lite@1.5": "DRAGIN-lite (1.5)",
    "prompted_searchr1": "Prompted agent", "adaptive_rag(router)": "Adaptive-RAG router",
    "random@mean_logprob": "Random gate (exact, rate of mean-logprob gate)", "gate:verbal_conf": "Verbal-confidence gate",
    "gate:mean_logprob": "Mean-logprob gate", "gate:consistency": "Self-consistency gate", "gate:probe": "Probe gate",
    "learned:g:hgb:D": "Learned gate, gain, GBT, D (pre-specified)", "learned:n:lr:D": "Learned gate, necessity, LR, D",
    "gate:oracle": "Oracle gate [privileged ceiling]"}
AGENT_POLICY = {"hiprag-7b": "hiprag", "asearcher-7b": "asearcher", "research-7b": "research", "r1searcher-7b": "r1searcher",
                "searchr1-7b": "searchr1", "stepsearch-7b": "stepsearch", "zerosearch-7b": "zerosearch", "selfrag-7b": "selfrag"}


# ------------------------------------------------------------------ scoring
_PUNCT = set(string.punctuation)


def norm(s) -> str:
    s = str(s or "").lower()
    s = "".join(ch for ch in s if ch not in _PUNCT)
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def _golds(golds):
    return [g for g in (norm(x) for x in golds) if g]


def score_cover(pred, golds):
    p = norm(pred)
    return float(any(g in p for g in _golds(golds)))


def score_wb(pred, golds):
    p = norm(pred)
    return float(any(re.search(r"\b" + re.escape(g) + r"\b", p) for g in _golds(golds)))


def score_em(pred, golds):
    p = norm(pred)
    return float(any(p == norm(g) for g in golds))


def score_f1(pred, golds):
    pt = norm(pred).split()
    best = 0.0
    for g in golds:
        gt = norm(g).split()
        same = sum((Counter(pt) & Counter(gt)).values())
        if same:
            pr, rc = same / len(pt), same / len(gt)
            best = max(best, 2 * pr * rc / (pr + rc))
    return best


SCORERS = {"cover": score_cover, "wb": score_wb, "em": score_em, "f1": score_f1}


def rescore(answers, golds_list):
    """Vectors of all four metrics for aligned answers and gold lists."""
    return {m: np.array([f(a, g) for a, g in zip(answers, golds_list)], float) for m, f in SCORERS.items()}


# ------------------------------------------------------------------ loading
def jl(p):
    with open(p) as f:
        return [json.loads(l) for l in f if l.strip()]


def gold_map(runs_root, model="qwen2.5-7b-it", sub=("e1", "none")):
    """id -> gold aliases, read from a closed-book run (gold lists are per question, not per model)."""
    g = {}
    for ds in DATASETS:
        p = os.path.join(runs_root, sub[0], model, sub[1], ds, "closed_book.jsonl")
        for r in jl(p):
            g[r["id"]] = r["_answers"]
    return g


def load_main_frames(out_dir):
    """All per-question policy frames of the main run (E1): base policies + cross-validated learned gates."""
    fr = os.path.join(out_dir, "frames")
    F = pd.read_csv(os.path.join(fr, "e1_policy_frames.csv.gz"), keep_default_na=False, na_values=[""])
    F["answer"] = F.answer.fillna("").astype(str)
    LG = pd.read_pickle(os.path.join(out_dir, "s2_learned_gate_oof.pkl"))
    L = LG["frames"].copy()
    L = L[~L.policy.str.endswith("LODO")]
    L["answer"] = L.answer.fillna("").astype(str)
    cols = ["policy", "model", "dataset", "id", "acc", "em", "f1", "calls", "searched", "tokens", "abstained",
            "answer", "n_correct", "a0g", "a1", "label"]
    A = pd.concat([F[cols], L[cols]], ignore_index=True)
    FE = pd.read_csv(os.path.join(fr, "e1_reader_features.csv.gz"), keep_default_na=False, na_values=[""])
    for c in ["cb_answer", "rag_answer", "question"]:
        FE[c] = FE[c].fillna("").astype(str)
    return A, FE, LG


def add_scores(df, gold):
    """Adds columns cover, wb, em_r, f1_r (rescored) for each row's answer."""
    g = [gold[i] for i in df.id.values]
    s = rescore(df.answer.values, g)
    df = df.copy()
    df["cover"], df["wb"], df["em_r"], df["f1_r"] = s["cover"], s["wb"], s["em"], s["f1"]
    return df


def label_vec(n_correct):
    n = np.asarray(n_correct, float)
    return np.where(n >= 6, "K", np.where(n <= 2, "U", "A"))


# ------------------------------------------------------------------ statistics
def macro(vals, ds):
    vals, ds = np.asarray(vals, float), np.asarray(ds)
    return float(np.mean([vals[ds == d].mean() for d in DATASETS if (ds == d).any()]))


def macro_cond(num, den, ds):
    num, den, ds = np.asarray(num, float), np.asarray(den, float), np.asarray(ds)
    v = [num[(ds == d)].sum() / den[(ds == d)].sum() for d in DATASETS if (ds == d).any() and den[ds == d].sum() > 0]
    return float(np.mean(v)) if v else np.nan


def boot_idx(ds, B, seed):
    """Dataset-stratified bootstrap index matrix (B, n)."""
    rng = np.random.default_rng(seed)
    ds = np.asarray(ds)
    out = np.empty((B, len(ds)), dtype=np.int32)
    for d in np.unique(ds):
        idx = np.where(ds == d)[0]
        out[:, idx] = idx[rng.integers(0, len(idx), (B, len(idx)))]
    return out


def boot_macro(vals, ds, I):
    """Bootstrap replicates of the macro mean for an index matrix from boot_idx."""
    vals, ds = np.asarray(vals, float), np.asarray(ds)
    reps = np.zeros(I.shape[0])
    dsv = ds[I[0]]
    for d in DATASETS:
        cols = np.where(dsv == d)[0]
        if len(cols):
            reps += vals[I[:, cols]].mean(1) / len([x for x in DATASETS if (ds == x).any()])
    return reps


def cluster_boot_macro(vals, ds, B=10000, seed=7):
    """Dataset-cluster bootstrap: resample the six datasets with replacement, macro mean of the drawn datasets."""
    rng = np.random.default_rng(seed)
    vals, ds = np.asarray(vals, float), np.asarray(ds)
    per = np.array([vals[ds == d].mean() for d in DATASETS])
    draws = rng.integers(0, len(DATASETS), (B, len(DATASETS)))
    return per[draws].mean(1)


def q(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return (float(np.quantile(x, 0.025)), float(np.quantile(x, 0.975))) if len(x) else (np.nan, np.nan)


def auroc(score, y):
    """AUROC with ties counted one half (Mann-Whitney)."""
    from scipy.stats import rankdata
    s, y = np.asarray(score, float), np.asarray(y, int)
    ok = np.isfinite(s)
    s, y = s[ok], y[ok]
    n1, n0 = y.sum(), (1 - y).sum()
    if n1 == 0 or n0 == 0:
        return np.nan
    r = rankdata(s)
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    run = 0.0
    for k, i in enumerate(order):
        run = max(run, min(1.0, (m - k) * p[i]))
        adj[i] = run
    return adj


def save_table(df, out_dir, name, floatfmt=".4f"):
    """CSV plus a Markdown copy under revision_outputs/tables/."""
    os.makedirs(out_dir, exist_ok=True)
    df.to_csv(os.path.join(out_dir, name + ".csv"), index=False)
    try:
        md = df.to_markdown(index=False, floatfmt=floatfmt)
    except ImportError:  # tabulate missing: plain pipe table
        cols = list(df.columns)
        fmt = lambda v: (format(v, floatfmt) if isinstance(v, (float, np.floating)) and np.isfinite(v) else str(v))
        md = "| " + " | ".join(cols) + " |\n|" + "---|" * len(cols) + "\n" + \
             "\n".join("| " + " | ".join(fmt(v) for v in r) + " |" for r in df.itertuples(index=False))
    open(os.path.join(out_dir, name + ".md"), "w").write(md + "\n")


def jdump(obj, path):
    def conv(o):
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        raise TypeError(type(o))
    json.dump(obj, open(path, "w"), indent=1, default=conv)
