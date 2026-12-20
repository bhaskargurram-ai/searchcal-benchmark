#!/usr/bin/env python3
"""R2-M13 and minor items: McNemar and paired-bootstrap checks, logged compute, FLARE/DRAGIN-lite settings (CPU).

1. Table 8 (12 learned configurations x 2 readers, nested 5x5 CV on the 3,000 main questions) and Table 9 (the four
   frozen learned D gates on the 3,000 fresh questions per reader): each gate against always-retrieve and against a
   random gate at its per-dataset call rate.
     * paired t-test of per-question differences (as in the paper; against random the comparison is the exact
       expectation of the random gate);
     * paired bootstrap p (dataset-stratified, 10,000; two-sided, null-shifted);
     * exact McNemar test (binomial on discordant pairs). Against always-retrieve the pairs are the gate's and
       always-retrieve's correctness. A random gate has no single realisation, so against random the test is run on
       1,000 realisations (exactly the gate's number of calls per dataset, drawn at random) and the median p and
       the share of realisations with p < 0.05 are reported.
   `same_conclusion` is true when all three tests agree on significance at 0.05 and on the sign.
2. Compute actually logged in the run files: prompt and generated tokens per experiment and model (reading calls,
   plus the extra calls that produce gate signals), records and retrieval calls. The run files hold no timestamps;
   GPU-hours were not recorded, so none are reported.
3. FLARE and DRAGIN-lite thresholds and settings, read from src/wts/methods/active.py, the method registry and
   configs/e1_main.yaml.

usage: python r2_m13_tests_compute.py OUT_DIR RUNS HELDOUT RAW_G1
"""
import glob
import json
import os
import re
import sys

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ipm_common as C  # noqa: E402
import r2_common as R  # noqa: E402

OUT, RUNS, HELD, RAW1 = sys.argv[1:5]
TAB = os.path.join(OUT, "tables")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
B, REAL = 10000, 1000


def mcnemar(x, y):
    b, c = int(((x == 1) & (y == 0)).sum()), int(((x == 0) & (y == 1)).sum())
    return (stats.binomtest(b, b + c, 0.5).pvalue if b + c else 1.0), b, c


def boot_p(d, ds, I):
    reps = C.boot_macro(d, ds, I)
    obs = C.macro(d, ds)
    return float(max(np.mean(np.abs(reps - reps.mean()) >= abs(obs)), 1 / len(reps)))


def tests(table, setting, reader, gate, dec, cb, rag, ds, I, rng):
    acc = np.where(dec, rag, cb)
    out = []
    # vs always-retrieve
    d = acc - rag
    pm, b, c = mcnemar(acc, rag)
    out.append({"table": table, "setting": setting, "reader": reader, "gate": gate, "contrast": "vs always-retrieve",
                "diff_pts": 100 * C.macro(d, ds), "p_t": stats.ttest_1samp(d, 0).pvalue, "p_boot": boot_p(d, ds, I),
                "p_mcnemar": pm, "mcnemar_discordant": f"{b} gate-only / {c} always-only", "share_realisations_p_lt_05": np.nan})
    # vs random at the same per-dataset rate
    rate = {x: dec[ds == x].mean() for x in C.DATASETS}
    rd = np.array([rate[x] for x in ds])
    d = acc - (rd * rag + (1 - rd) * cb)
    ps = []
    for _ in range(REAL):
        r = np.zeros(len(dec), bool)
        for x in C.DATASETS:
            idx = np.where(ds == x)[0]
            r[rng.choice(idx, int(dec[idx].sum()), replace=False)] = True
        ps.append(mcnemar(acc, np.where(r, rag, cb))[0])
    ps = np.array(ps)
    out.append({"table": table, "setting": setting, "reader": reader, "gate": gate, "contrast": "vs random at same rate",
                "diff_pts": 100 * C.macro(d, ds), "p_t": stats.ttest_1samp(d, 0).pvalue, "p_boot": boot_p(d, ds, I),
                "p_mcnemar": float(np.median(ps)), "mcnemar_discordant": f"median over {REAL} random realisations",
                "share_realisations_p_lt_05": float((ps < 0.05).mean())})
    return out


# ------------------------------------------------------------------ 1. tests
fr = R.frames_cached(OUT, RUNS, HELD, os.path.join(os.path.dirname(RUNS), "r2_frames.pkl"))
A, _, _ = C.load_main_frames(OUT)
rng = np.random.default_rng(71)
rows = []
for model in C.READERS:
    tr = fr[("main", model)]
    ds = tr.dataset.values
    I = C.boot_idx(ds, B, seed=72)
    cb, rag = tr.cb_cover.values, tr.rag_cover.values
    Am = A[A.model == model]
    for p in sorted(x for x in Am.policy.unique() if x.startswith("learned:") and not x.endswith("LODO")):
        g = Am[Am.policy == p].set_index("id").loc[tr.id]
        dec = g.searched.values > 0
        assert np.allclose(np.where(dec, rag, cb), g.acc.values)
        rows += tests("Table 8", "nested CV, main questions", C.READER_NAME[model], p, dec, cb, rag, ds, I, rng)
    te = fr[("fresh", model)]
    dsf = te.dataset.values
    If = C.boot_idx(dsf, B, seed=73)
    for p in R.LEARNED:
        rows += tests("Table 9", "frozen, fresh questions", C.READER_NAME[model], p, te["dec:" + p].values,
                      te.cb_cover.values, te.rag_cover.values, dsf, If, rng)
    print(model, flush=True)
T = pd.DataFrame(rows)
sig = lambda p: p < 0.05
T["same_conclusion"] = (sig(T.p_t) == sig(T.p_boot)) & (sig(T.p_t) == sig(T.p_mcnemar))
C.save_table(T, TAB, "r2_mcnemar_and_paired_boot")

# ------------------------------------------------------------------ 2. logged compute
def records():
    for f in glob.glob(os.path.join(RUNS, "e*", "**", "*.jsonl"), recursive=True):
        yield f.split(os.sep)[len(RUNS.rstrip(os.sep).split(os.sep))], f
    for f in glob.glob(os.path.join(HELD, "e1", "**", "*.jsonl"), recursive=True):
        yield "fresh (G6)", f
    for f in glob.glob(os.path.join(RAW1, "**", "*.jsonl"), recursive=True):
        yield "abstention 2x2 (G1)", f


comp = {}
for exp, f in records():
    parts = f.split(os.sep)
    model = next((p for p in parts if p in C.READERS or p.endswith("-7b")), "?")
    k = (exp, model)
    s = comp.setdefault(k, {"files": 0, "records": 0, "prompt_tokens": 0, "gen_tokens": 0, "signal_prompt_tokens": 0,
                            "signal_gen_tokens": 0, "retrieval_calls": 0, "records_with_timestamp": 0})
    s["files"] += 1
    with open(f) as h:
        for line in h:
            r = json.loads(line)
            x = r.get("extra") or {}
            s["records"] += 1
            s["prompt_tokens"] += int(r.get("prompt_tokens") or 0)
            s["gen_tokens"] += int(r.get("gen_tokens") or 0)
            s["signal_prompt_tokens"] += int(x.get("signal_prompt_tokens") or 0)
            s["signal_gen_tokens"] += int(x.get("signal_gen_tokens") or 0)
            s["retrieval_calls"] += int(r.get("n_calls") or 0)
            s["records_with_timestamp"] += int(any(re.search("time|elapsed|latency|duration", key) for key in list(r) + list(x)))
CP = pd.DataFrame([{"experiment": e, "model": m, **v} for (e, m), v in sorted(comp.items())])
CP["total_tokens"] = CP.prompt_tokens + CP.gen_tokens + CP.signal_prompt_tokens + CP.signal_gen_tokens
tot = CP.drop(columns=["experiment", "model"]).sum()
CP = pd.concat([CP, pd.DataFrame([{"experiment": "all logged", "model": "all", **tot.to_dict()}])], ignore_index=True)
CP["note"] = ""
CP.loc[CP.experiment == "all logged", "note"] = ("No run record has a timestamp or duration field; GPU-hours were not recorded. "
                                                 "Not logged at all: the 8-sample label generations and probe passes.")
C.save_table(CP, TAB, "r2_compute_summary", floatfmt=".0f")

# ------------------------------------------------------------------ 3. FLARE / DRAGIN-lite settings
src = open(os.path.join(ROOT, "src", "wts", "methods", "active.py")).read()
cfg = open(os.path.join(ROOT, "configs", "e1_main.yaml")).read()
assert "def __init__(self, theta: float, k: int = 3, max_sentences: int = 6, max_calls: int = 6)" in src
assert "return mp < self.theta, mp" in src and "return best > self.theta, best" in src
assert "flare@0.3, flare@0.5, dragin_lite@1.0, dragin_lite@1.5" in cfg
HP = pd.DataFrame([
    ("FLARE", "thresholds run", "theta = 0.3 and 0.5 (flare@0.3, flare@0.5); code default 0.4 unused", "configs/e1_main.yaml"),
    ("FLARE", "trigger", "retrieve if min token probability in the draft's first sentence < theta", "active.py FLARE.trigger"),
    ("FLARE", "query", "draft's first sentence with tokens of probability < beta = 0.4 removed; if fewer than 3 words remain, question + kept words", "active.py FLARE.query"),
    ("DRAGIN-lite", "thresholds run", "theta = 1.0 and 1.5 (dragin_lite@1.0, @1.5); code default 1.2 unused", "configs/e1_main.yaml"),
    ("DRAGIN-lite", "trigger", "retrieve if max top-5 renormalised token entropy over content tokens of the first sentence > theta (no attention or position weight; the class docstring's 'position weight' is not applied in the code)", "active.py DRAGINLite.trigger"),
    ("DRAGIN-lite", "query", "question + content words before the most uncertain token (stop-word list in active.py)", "active.py DRAGINLite.query"),
    ("both", "passages per call k", "3 (method default; configs set k: null)", "ActiveRAG.__init__"),
    ("both", "max sentences / max calls", "6 / 6 (E4 caps override max calls)", "ActiveRAG.__init__"),
    ("both", "draft decoding", "greedy (temperature 0), up to 64 tokens per sentence, top-5 logprobs, stop at newline", "ActiveRAG.run"),
    ("both", "forced answer", "if no answer after 6 sentences: one RAG answer of up to 32 tokens from the last passages", "ActiveRAG.run"),
    ("both", "retriever", "E5 over Wikipedia-2018 (IVF-PQ, nprobe 256, refine 50, exact flat re-rank)", "configs/e1_main.yaml"),
], columns=["method", "setting", "value", "source"])
C.save_table(HP, TAB, "r2_baseline_hyperparams")

C.jdump({"tests": T.round(6).to_dict("records"), "agree_share": float(T.same_conclusion.mean()),
         "compute_totals": CP[CP.experiment == "all logged"].to_dict("records")}, os.path.join(OUT, "r2_m13_summary.json"))
print(T[["table", "reader", "gate", "contrast", "diff_pts", "p_t", "p_boot", "p_mcnemar", "share_realisations_p_lt_05", "same_conclusion"]].round(4).to_string())
print("same conclusion:", int(T.same_conclusion.sum()), "/", len(T))
print(CP[["experiment", "model", "records", "total_tokens", "retrieval_calls", "records_with_timestamp"]].to_string())
