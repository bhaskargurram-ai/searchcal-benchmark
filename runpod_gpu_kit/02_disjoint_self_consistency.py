#!/usr/bin/env python3
"""02 - Disjoint closed-book samples with saved texts (M2 / Q3, M1 / Q6).

For each reader (Qwen2.5-7B-Instruct, Llama-3.1-8B-Instruct) and each of the 3,000 main questions: 16 closed-book
answers at temperature 1 (top-p 1, 32 tokens, stop at newline; the exact prompt of wts.labels.necessity_labels),
drawn with a seed different from the original labels (seed 0), split into two disjoint sets of 8:
  set A -> K/A/U labels, rebuilt under cover match AND whole-word match from the saved texts;
  set B -> the self-consistency signal (share of the most frequent answer), disjoint from the labels.
Plus one greedy answer as a drift check against the archived greedy answer (cb_greedy in the label files).
Every sample text is saved with its cover and whole-word correctness.
-> outputs/disjoint_sc/{qwen,llama}_main_8samples.jsonl.gz   (each row holds set A and set B, 8 samples each)

usage: python 02_disjoint_self_consistency.py [--seed 20261220] [--batch 512]
"""
import argparse
import os
import sys

import common as K

ap = argparse.ArgumentParser()
ap.add_argument("--seed", type=int, default=20261220)
ap.add_argument("--batch", type=int, default=512)
ap.add_argument("--only", default=None)
a = ap.parse_args()
key = K.per_model(sys.argv, list(K.READERS))
tag, hf = K.READERS[key]
P = os.path.join(K.OUT, "disjoint_sc", f"{key}_main_8samples.jsonl.gz")
part = os.path.join(K.WORK, "disjoint_sc", f"{key}.jsonl")
exs = K.questions("main")
if os.path.exists(P):
    print(f"[skip] {P} exists")
    sys.exit(0)

from wts import prompts as Pm  # noqa: E402
from wts.methods.baselines import clean_short  # noqa: E402

done = {r["id"]: r for r in K.jl_read(part)}
todo = [e for e in exs if e.id not in done]
T = K.Timer("02_disjoint_self_consistency", f"{key}: 16 samples + greedy, {len(todo)} questions")
if todo:
    llm = K.load_llm(hf)
    os.makedirs(os.path.dirname(part), exist_ok=True)
    for i in range(0, len(todo), a.batch):
        chunk = todo[i:i + a.batch]
        ps = [llm.chat([{"role": "system", "content": Pm.SYSTEM}, {"role": "user", "content": Pm.closed_book(e.question)}])
              for e in chunk]
        samples = llm.generate(ps, max_tokens=32, temperature=1.0, top_p=1.0, n=16, stop=["\n"], seed=a.seed + i)
        greedy = llm.generate(ps, max_tokens=32, temperature=0.0, stop=["\n"])
        with open(part, "a") as f:
            for e, gs, g0 in zip(chunk, samples, greedy):
                ans = [clean_short(g.text) for g in gs]
                row = {"id": e.id, "dataset": e.dataset, "reader": tag, "seed": a.seed + i, "greedy": clean_short(g0[0].text)}
                for s, sl in (("a", ans[:8]), ("b", ans[8:])):
                    cov = [K.score_cover(x, e.answers) for x in sl]
                    wb = [K.score_wb(x, e.answers) for x in sl]
                    row[f"samples_{s}"] = [{"text": x, "cover": c, "wb": w} for x, c, w in zip(sl, cov, wb)]
                    row[f"n_correct_{s}_cover"], row[f"n_correct_{s}_wb"] = int(sum(cov)), int(sum(wb))
                    row[f"label_{s}_cover"], row[f"label_{s}_wb"] = K.label_of(sum(cov)), K.label_of(sum(wb))
                    row[f"consistency_{s}"] = K.consistency(sl)
                row["greedy_cover"], row["greedy_wb"] = K.score_cover(row["greedy"], e.answers), K.score_wb(row["greedy"], e.answers)
                f.write(K.json.dumps(row) + "\n")
        print(f"{key}: {min(i + a.batch, len(todo))}/{len(todo)}", flush=True)
rows = {r["id"]: r for r in K.jl_read(part)}
assert all(e.id in rows for e in exs), "incomplete; re-run to resume"
K.jl_write(P, [rows[e.id] for e in exs])
T.log(n_questions=len(todo), extra={"reader": tag, "samples_per_question": 16, "seed": a.seed})
if todo:
    K.drop_model_cache(hf)
