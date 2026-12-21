#!/usr/bin/env python3
"""07 - Agent accuracy with no search call allowed (B = 0), all seven RL checkpoints, 3,000 main questions (TACL A4).

Each agent runs its released checkpoint with the paper's inference protocol (wts.methods.agents.TagAgent: own prompt,
stop strings, max turns, greedy) and a hard cap of zero calls - the E4 cap mechanism: any search request is answered
with the budget message ("Search budget exhausted. Answer now with the information you have.") instead of passages,
so the agent must answer from its own knowledge. The retriever is a stub that fails if it is ever called.
-> outputs/agents_b0/<agent>.jsonl.gz  (with cover and whole-word scores and the number of blocked search requests)

usage: python 07_agents_budget0.py [--agents searchr1,zerosearch,stepsearch,hiprag,r1searcher,research,asearcher]
"""
import argparse
import os
import sys

import common as K

ALL = ["searchr1", "zerosearch", "stepsearch", "hiprag", "r1searcher", "research", "asearcher"]
ap = argparse.ArgumentParser()
ap.add_argument("--agents", default=",".join(ALL))
ap.add_argument("--batch", type=int, default=256)
ap.add_argument("--only", default=None)
a = ap.parse_args()
key = K.per_model(sys.argv, a.agents.split(","))
tag, hf = K.AGENTS[key]
P = os.path.join(K.OUT, "agents_b0", f"{key}.jsonl.gz")
if os.path.exists(P):
    print(f"[skip] {P} exists")
    sys.exit(0)

from wts.methods import Ctx  # noqa: E402
from wts.runner import run_method  # noqa: E402


class NoRetriever:
    name = "none"

    def search(self, *args, **kw):
        raise AssertionError("B = 0: the retriever must not be called")


exs = K.questions("main")
by_ds = {}
for e in exs:
    by_ds.setdefault(e.dataset, []).append(e)
T = K.Timer("07_agents_budget0", f"{key}: B = 0, {len(exs)} questions")
llm = K.load_llm(hf, gpu_mem=0.80)
for ds, xs in by_ds.items():
    ctx = Ctx(llm=llm, retriever=NoRetriever(), k=None, max_calls=0, abstain_prompt=False, seed=0)
    run_method(key, xs, ctx, os.path.join(K.WORK, "agents_b0", key, ds, f"{key}_cap0.jsonl"), batch=a.batch)
rows = []
for ds, xs in by_ds.items():
    got = {r["id"]: r for r in K.jl_read(os.path.join(K.WORK, "agents_b0", key, ds, f"{key}_cap0.jsonl"))}
    for e in xs:
        r = got[e.id]
        assert r.get("n_calls", 0) == 0, (key, e.id)
        r.update(agent=tag, budget=0, cover=K.score_cover(r.get("answer", ""), e.answers), wb=K.score_wb(r.get("answer", ""), e.answers),
                 blocked=(r.get("extra") or {}).get("budget_blocked", 0))
        rows.append(r)
K.jl_write(P, rows)
T.log(n_questions=len(rows), extra={"agent": tag, "acc_cover": sum(r["cover"] for r in rows) / len(rows),
                                    "share_blocked": sum(r["blocked"] > 0 for r in rows) / len(rows)})
K.drop_model_cache(hf)
