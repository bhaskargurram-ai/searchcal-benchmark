#!/usr/bin/env bash
# Writes runpod_manifest.json and zips ONLY the compact results into runpod_gpu_outputs_r4.zip
# (no model weights, no index or corpus files, no scratch). Under SC_MOCK=1 everything gets a _mock suffix.
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
python -u make_manifest.py
python - <<'PY'
import os, zipfile
import common as K
sfx = "_mock" if K.MOCK else ""
keep = ["qpp_scores", "disjoint_sc", "agent_controls", "latency", "rag_draws", "judge", "agents_b0", "sweep"]
files = [(os.path.join(K.OUT, d, f), f"outputs/{d}/{f}") for d in keep if os.path.isdir(os.path.join(K.OUT, d))
         for f in sorted(os.listdir(os.path.join(K.OUT, d))) if not f.endswith(".tmp") and os.path.isfile(os.path.join(K.OUT, d, f))]
files += [(p, a) for p, a in ((K.TIMING, "timing_log.json"), (os.path.join(K.KIT, f"runpod_manifest{sfx}.json"), "runpod_manifest.json")) if os.path.exists(p)]
zp = os.path.join(K.KIT, f"runpod_gpu_outputs_r4{sfx}.zip")
with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
    for p, a in files:
        z.write(p, a)
print(f"{zp}  {os.path.getsize(zp) / 1e6:.2f} MB  {len(files)} files")
for _, a in files:
    print("  ", a)
PY
