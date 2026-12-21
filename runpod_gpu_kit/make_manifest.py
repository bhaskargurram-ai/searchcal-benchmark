#!/usr/bin/env python3
"""runpod_manifest.json: every result file with size, rows and SHA-256; jobs finished; GPU; total logged GPU-hours;
library versions; the kit version the results were produced with."""
import datetime as dt
import gzip
import hashlib
import json
import os
import platform

import common as K

files = []
for d in ("qpp_scores", "disjoint_sc", "agent_controls", "latency", "rag_draws", "judge", "agents_b0", "sweep"):
    p = os.path.join(K.OUT, d)
    for f in sorted(os.listdir(p)) if os.path.isdir(p) else []:
        fp = os.path.join(p, f)
        if not os.path.isfile(fp) or f.endswith(".tmp"):
            continue
        h = hashlib.sha256(open(fp, "rb").read()).hexdigest()
        rows = None
        if f.endswith(".jsonl.gz"):
            with gzip.open(fp, "rt") as g:
                rows = sum(1 for _ in g)
        elif f.endswith(".csv"):
            rows = sum(1 for _ in open(fp)) - 1
        files.append({"path": f"outputs/{d}/{f}", "bytes": os.path.getsize(fp), "rows": rows, "sha256": h})
timing = json.load(open(K.TIMING)) if os.path.exists(K.TIMING) else []
vers = {}
for m in ("torch", "vllm", "transformers", "sentence_transformers", "faiss", "pyserini", "numpy"):
    try:
        vers[m] = __import__(m).__version__
    except Exception as e:  # noqa: BLE001
        vers[m] = f"unavailable ({type(e).__name__})"
kit = json.load(open(os.path.join(K.KIT, "kit_manifest.json"))) if os.path.exists(os.path.join(K.KIT, "kit_manifest.json")) else {}
m = {"created_utc": dt.datetime.now(dt.timezone.utc).isoformat(), "kit_version": kit.get("kit_version"),
     "kit_built_from_commit": kit.get("repo_commit"), "jobs_done": sorted(f[6:] for f in os.listdir(K.OUT) if f.startswith(".done_")) if os.path.isdir(K.OUT) else [],
     "gpu": K.gpu_info(), "python": platform.python_version(), "libraries": vers,
     "total_logged_gpu_hours": round(sum(t.get("gpu_hours", 0) for t in timing), 3), "timing_records": len(timing),
     "files": files}
json.dump(m, open(os.path.join(K.KIT, "runpod_manifest_mock.json" if K.MOCK else "runpod_manifest.json"), "w"), indent=1)
print(f"runpod_manifest.json: {len(files)} files, {m['total_logged_gpu_hours']} GPU-h logged, jobs {m['jobs_done']}")
