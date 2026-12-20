#!/usr/bin/env python3
"""R3 Part B: fill runpod_gpu_kit/data from the released runs, copy the wts package in, write kit_manifest.json and
zip the kit as searchcal_runpod_gpu_kit.zip (CPU only).

data/questions_main.jsonl.gz   the 3,000 E1 questions: id, dataset, question, gold answers, meta, and the top-5
                               passage IDs the Qwen single-retrieval run retrieved (drift check for job 01)
data/questions_fresh.jsonl.gz  the 3,000 G6 fresh questions, same fields
data/subset600_ids.json        100 main questions per dataset (seed 0) for job 03
data/latency200_ids.json       200 main questions (34, 34, 33, 33, 33, 33 in dataset order; seed 0) for job 04
data/latency200_decisions.json the learned necessity gate's (LR, D) released cross-validated decision for them (Qwen)
data/gate_params.json          the mean-logprob threshold of each reader (lambda = 0.1 rule on all main questions)
data/e3_doc_ids.jsonl.gz       every saved E3 search call's passage IDs, with gold answers (job 01, part B)

usage: python r3_build_runpod_kit.py REPO_ROOT
"""
import glob
import hashlib
import json
import os
import shutil
import subprocess
import sys
import zipfile

import numpy as np

ROOT = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else ".")
sys.path.insert(0, os.path.join(ROOT, "revision_scripts"))
import ipm_common as C  # noqa: E402
import r2_common as R  # noqa: E402
from an_learned import pick_tau  # noqa: E402

KIT = os.path.join(ROOT, "runpod_gpu_kit")
DATA = os.path.join(KIT, "data")
RUNS = os.path.join(ROOT, ".repro_work", "runs")
HELD = os.path.join(ROOT, ".repro_work", "gpu", "raw_g6_heldout", "heldout")
os.makedirs(DATA, exist_ok=True)


def wjl(path, rows):
    import gzip
    with open(path, "wb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as g:   # mtime 0: byte-stable rebuilds
        g.write("".join(json.dumps(r) + "\n" for r in rows).encode())


def qset(root):
    rows = []
    for ds in C.DATASETS:
        cb = C.jl(os.path.join(root, "e1", "qwen2.5-7b-it", "none", ds, "closed_book.jsonl"))
        rag = {r["id"]: r for r in C.jl(os.path.join(root, "e1", "qwen2.5-7b-it", "e5", ds, "single_rag.jsonl"))}
        for r in sorted(cb, key=lambda r: r["id"]):
            d = rag[r["id"]].get("doc_ids") or [[]]
            rows.append({"id": r["id"], "dataset": ds, "question": r["_question"], "answers": r["_answers"],
                         "meta": r.get("_meta", {}), "e1_top5_doc_ids": [str(x) for x in d[0]]})
    return rows


main, fresh = qset(RUNS), qset(HELD)
assert len(main) == len(fresh) == 3000 and not ({r["id"] for r in main} & {r["id"] for r in fresh})
wjl(os.path.join(DATA, "questions_main.jsonl.gz"), main)
wjl(os.path.join(DATA, "questions_fresh.jsonl.gz"), fresh)
ids = {ds: sorted(r["id"] for r in main if r["dataset"] == ds) for ds in C.DATASETS}
rng = np.random.default_rng(0)
sub600 = sorted(x for ds in C.DATASETS for x in rng.choice(ids[ds], 100, replace=False))
rng = np.random.default_rng(0)
lat = sorted(x for k, ds in enumerate(C.DATASETS) for x in rng.choice(ids[ds], 34 if k < 2 else 33, replace=False))
json.dump(sub600, open(os.path.join(DATA, "subset600_ids.json"), "w"))
json.dump(lat, open(os.path.join(DATA, "latency200_ids.json"), "w"))

fr = R.frames_cached(os.path.join(ROOT, "revision_outputs"), RUNS, HELD, os.path.join(ROOT, ".repro_work", "r2_frames.pkl"))
tr = fr[("main", "qwen2.5-7b-it")].set_index("id")
json.dump({i: bool(tr.loc[i, "dec:learned:n:lr:D"]) for i in lat}, open(os.path.join(DATA, "latency200_decisions.json"), "w"))
gp = {}
for m in C.READERS:
    t = fr[("main", m)]
    gp[m] = {"mean_logprob_tau": float(pick_tau(-t.mean_logprob.values, t.cb_cover.values, t.rag_cover.values, 0.1)),
             "rule": "retrieve if -mean_logprob > tau; tau maximises acc - 0.1 calls on all 3,000 main questions (41-quantile grid)"}
json.dump(gp, open(os.path.join(DATA, "gate_params.json"), "w"), indent=1)

gold = {r["id"]: r["answers"] for r in main}
e3 = []
for f in sorted(glob.glob(os.path.join(RUNS, "e3", "*", "*", "*", "*.jsonl"))):
    p = f.split(os.sep)
    for r in C.jl(f):
        e3.append({"system": p[-4], "method": p[-1][:-6], "retriever": p[-3], "dataset": p[-2], "id": r["id"],
                   "answers": gold.get(r["id"], r["_answers"]), "calls": [[str(x) for x in c] for c in (r.get("doc_ids") or [])]})
wjl(os.path.join(DATA, "e3_doc_ids.jsonl.gz"), e3)

# the wts package (no caches), so the kit needs nothing from the repository
dst = os.path.join(KIT, "wts")
shutil.rmtree(dst, ignore_errors=True)
shutil.copytree(os.path.join(ROOT, "src", "wts"), dst, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))

commit = subprocess.run(["git", "-C", ROOT, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
SKIP = ("outputs", "work", "logs", "__pycache__")          # also outputs_mock/, work_mock/
GENERATED = ("kit_manifest.json", "timing_log", "runpod_manifest", "runpod_gpu_outputs")
files = sorted(os.path.relpath(os.path.join(d, f), KIT) for d, dirs, fs in os.walk(KIT)
               if not any(part.startswith(SKIP) for part in os.path.relpath(d, KIT).split(os.sep)) for f in fs
               if not f.endswith((".pyc", ".zip")) and not f.startswith(GENERATED))
man = {"kit_version": "r3-1", "repo_commit": commit, "files": [{"path": f, "sha256": hashlib.sha256(open(os.path.join(KIT, f), "rb").read()).hexdigest()} for f in files],
       "question_sets": {"main": len(main), "fresh": len(fresh), "subset600": len(sub600), "latency200": len(lat)},
       "e3_rows": len(e3), "e3_calls": sum(len(r["calls"]) for r in e3)}
json.dump(man, open(os.path.join(KIT, "kit_manifest.json"), "w"), indent=1)
Z = os.path.join(ROOT, "searchcal_runpod_gpu_kit.zip")
with zipfile.ZipFile(Z, "w", zipfile.ZIP_DEFLATED) as z:
    for f in files + ["kit_manifest.json"]:
        info = zipfile.ZipInfo.from_file(os.path.join(KIT, f), os.path.join("runpod_gpu_kit", f))
        if f.endswith(".sh"):
            info.external_attr = 0o100755 << 16
        with open(os.path.join(KIT, f), "rb") as h:
            z.writestr(info, h.read(), zipfile.ZIP_DEFLATED)
names = zipfile.ZipFile(Z).namelist()
assert not any(n.endswith((".pkl", ".tgz", ".xz", ".index")) or any(f"/{s}" in n for s in ("outputs", "work", "logs/")) or "_mock" in n
               for n in names), "scratch, outputs or mock files would be packed"
print(Z, f"{os.path.getsize(Z) / 1e6:.2f} MB", len(names), "files")
print(json.dumps({k: v for k, v in man.items() if k != "files"}, indent=1))
