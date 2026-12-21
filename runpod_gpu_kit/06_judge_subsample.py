#!/usr/bin/env python3
"""06 - Fixed-rubric judge for the 600-question subsample (TACL A2), validated against the human audit labels.

Judge: an open-weights instruction model ($SC_JUDGE, default Qwen/Qwen2.5-72B-Instruct-AWQ), greedy, one label per
answer from RUBRIC below. It reads:
  * calibration  the human-labelled rows of the paper's correctness audit on which both annotators agree
                 (data/r4/judge_calibration.jsonl.gz): its agreement with the humans is the judge's validation;
  * subsample    600 main questions (data/r4/judge600_ids.json) x both readers: the greedy closed-book answer (a0),
                 the archived single-retrieval answer (a1), the 8 re-drawn closed-book samples of Round 3 (set A),
                 and, if job 05 has run, the greedy single-retrieval answer on the exact index (a1_exact).
-> outputs/judge/judge_calibration.jsonl.gz, outputs/judge/judge_subsample.jsonl.gz

usage: python 06_judge_subsample.py [--batch 512]
"""
import argparse
import gzip
import json
import os
import re
import sys

import common as K

RUBRIC = """You are checking whether a short answer to a question is correct.

Question: {q}
Reference answers (any one of them is correct): {golds}
Answer to check: {a}

Rules:
- The reference answers are the standard. Use your own knowledge only to recognise aliases, other names, spelling
  or format variants (dates, numbers, units) and equivalent expressions of a reference answer.
- The answer is CORRECT if it states one of the reference answers or an equivalent of it. Extra words or a full
  sentence are fine, as long as the answer commits to a correct value.
- The answer is INCORRECT if it states a different value, names only part of a required answer, lists several
  candidates without committing to the right one, refuses, says it does not know, or does not answer the question.
- Reply UNSURE only if the question or the reference answers are ambiguous or time-dependent so that the answer
  cannot be judged.

Reply with exactly one word: CORRECT, INCORRECT or UNSURE."""

ap = argparse.ArgumentParser()
ap.add_argument("--batch", type=int, default=512)
a = ap.parse_args()
OUTD = os.path.join(K.OUT, "judge")
P_CAL, P_SUB = os.path.join(OUTD, "judge_calibration.jsonl.gz"), os.path.join(OUTD, "judge_subsample.jsonl.gz")
if os.path.exists(P_CAL) and os.path.exists(P_SUB):
    print("[skip] judge outputs exist")
    sys.exit(0)

cal = K.jl_read(os.path.join(K.R4, "judge_calibration.jsonl.gz"))
items = K.jl_read(os.path.join(K.R4, "judge_items.jsonl.gz"))
for key, (tag, _) in K.READERS.items():                         # a1 on the exact index, from job 05
    rd = {r["id"]: r for r in K.jl_read(os.path.join(K.OUT, "rag_draws", f"{key}_main.jsonl.gz"))}
    for it in [x for x in items if x["reader"] == tag and x["item"] == "a1" and x["qid"] in rd]:
        items.append({**it, "item": "a1_exact", "answer": rd[it["qid"]]["greedy_exact"]["text"]})


def parse(t):
    m = re.search(r"\b(CORRECT|INCORRECT|UNSURE)\b", t.upper())
    return m.group(1) if m else "UNPARSED"


T = K.Timer("06_judge_subsample", f"judge {K.JUDGE}: {len(cal)} calibration + {len(items)} subsample items")
llm = K.load_llm(K.JUDGE, gpu_mem=0.90, max_model_len=4096)
for rows, path in ((cal, P_CAL), (items, P_SUB)):
    out = []
    for i in range(0, len(rows), a.batch):
        chunk = rows[i:i + a.batch]
        ps = [llm.chat([{"role": "user", "content": RUBRIC.format(q=r["question"], golds="; ".join(r["answers"]), a=r["answer"])}])
              for r in chunk]
        gens = llm.generate(ps, max_tokens=4, temperature=0.0)
        for r, g in zip(chunk, gens):
            out.append({**r, "judge_raw": g[0].text, "judge": parse(g[0].text), "judge_model": K.JUDGE,
                        "cover": K.score_cover(r["answer"], r["answers"]), "wb": K.score_wb(r["answer"], r["answers"])})
        print(f"{os.path.basename(path)}: {min(i + a.batch, len(rows))}/{len(rows)}", flush=True)
    K.jl_write(path, out)
cal_out = K.jl_read(P_CAL)
agree = sum(r["judge"] == r["human"] for r in cal_out) / max(1, len(cal_out))
T.log(n_questions=len(items) + len(cal), extra={"judge": K.JUDGE, "calibration_agreement_with_humans": round(agree, 4)})
print(f"judge vs human agreement on {len(cal_out)} calibration answers: {agree:.3f}")
K.drop_model_cache(K.JUDGE)
