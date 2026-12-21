"""Shared helpers for the SEARCHCAL RunPod GPU kit: paths, question sets, scoring, timing log, one model per process.

Environment variables (set by setup_pod.sh / RUNPOD_README.md):
  SC_DATA   folder with e5_Flat.index, wiki-18.jsonl and e5_ivfpq/ (default /workspace/sc_data)
  SC_OUT    where outputs go (default <kit>/outputs)
  SC_WORK   scratch for resumable intermediate files (default <kit>/work)
  HF_HOME   Hugging Face cache (models); HF_TOKEN for the gated Llama-3.1-8B-Instruct
"""
from __future__ import annotations

import datetime as _dt
import gzip
import json
import os
import re
import string
import subprocess
import sys
import time
from collections import Counter

KIT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, KIT)                       # the kit ships its own copy of the wts package
DATA = os.path.join(KIT, "data")
MOCK = os.environ.get("SC_MOCK") == "1"       # CPU dry run with a tiny fake index and a mock LLM (see mock.py)
OUT = os.environ.get("SC_OUT", os.path.join(KIT, "outputs_mock" if MOCK else "outputs"))
WORK = os.environ.get("SC_WORK", os.path.join(KIT, "work_mock" if MOCK else "work"))
SC_DATA = os.path.join(WORK, "mock_data") if MOCK else os.environ.get("SC_DATA", "/workspace/sc_data")
TIMING = os.path.join(KIT, "timing_log_mock.json" if MOCK else "timing_log.json")
FLAT = os.path.join(SC_DATA, "e5_Flat.index")
WIKI = os.path.join(SC_DATA, "wiki-18.jsonl")
IVF = os.path.join(SC_DATA, "e5_ivfpq", "e5_ivfpq.index")
READERS = {"qwen": ("qwen2.5-7b-it", "Qwen/Qwen2.5-7B-Instruct"), "llama": ("llama3.1-8b-it", "meta-llama/Llama-3.1-8B-Instruct")}
AGENTS = {"research": ("research-7b", "agentrl/ReSearch-Qwen-7B-Instruct"),
          "r1searcher": ("r1searcher-7b", "XXsongLALA/Qwen-2.5-7B-base-RAG-RL"),
          "stepsearch": ("stepsearch-7b", "Zill1/StepSearch-7B-Base"),
          "searchr1": ("searchr1-7b", "PeterJinGo/SearchR1-nq_hotpotqa_train-qwen2.5-7b-em-ppo"),
          "zerosearch": ("zerosearch-7b", "Alibaba-NLP/ZeroSearch_wiki_V2_Qwen2.5_7B"),
          "hiprag": ("hiprag-7b", "qualidea1217/Qwen2.5-7B-Instruct-GRPO-HiPRAG"),
          "asearcher": ("asearcher-7b", "inclusionAI/ASearcher-Local-7B")}      # the seven E1 checkpoints (configs/e1_main.yaml)
R4 = os.path.join(DATA, "r4")
JUDGE = os.environ.get("SC_JUDGE", "Qwen/Qwen2.5-72B-Instruct-AWQ")


# ------------------------------------------------------------------ io
def jl_read(path):
    op = gzip.open if path.endswith(".gz") else open
    if not os.path.exists(path):
        return []
    with op(path, "rt") as f:
        return [json.loads(l) for l in f if l.strip()]


def jl_write(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    op = gzip.open if path.endswith(".gz") else open
    with op(tmp, "wt") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    os.replace(tmp, path)


def questions(split):
    """The exact question sets of the paper: 'main' (3,000 E1 questions), 'fresh' (3,000 G6 questions),
    'subset600' (100 per dataset, seed 0), 'latency200' (stratified, seed 0) and 'judge600' (Round 4)."""
    from wts.data import Example

    sub = {"subset600": "subset600_ids.json", "latency200": "latency200_ids.json", "judge600": os.path.join("r4", "judge600_ids.json")}
    rows = jl_read(os.path.join(DATA, f"questions_{'fresh' if split == 'fresh' else 'main'}.jsonl.gz"))
    if split in sub:
        keep = set(json.load(open(os.path.join(DATA, sub[split]))))
        rows = [r for r in rows if r["id"] in keep]
    return [Example(id=r["id"], question=r["question"], answers=r["answers"], dataset=r["dataset"], meta=r.get("meta", {}))
            for r in rows]


# ------------------------------------------------------------------ scoring (identical to revision_scripts/ipm_common.py)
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


def gold_in_text(text, golds):
    return score_cover(text, golds)          # same test as the gold-removed retriever: normalised substring


def label_of(c, hi=6, lo=2):
    return "K" if c >= hi else "U" if c <= lo else "A"


def consistency(answers):
    top = Counter(a.lower() for a in answers).most_common(1)
    return (top[0][1] / len(answers)) if top else 0.0


# ------------------------------------------------------------------ timing log
def gpu_info():
    info = {"gpus": [], "driver": None}
    try:
        q = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
                           capture_output=True, text=True, timeout=20).stdout.strip().splitlines()
        for line in q:
            name, mem, drv = [x.strip() for x in line.split(",")]
            info["gpus"].append({"name": name, "memory": mem})
            info["driver"] = drv
    except Exception as e:  # noqa: BLE001
        info["error"] = repr(e)
    return info


class Timer:
    """Wall-clock timer for one job; .log() appends a record to timing_log.json."""

    def __init__(self, script, job):
        self.script, self.job, self.t0 = script, job, time.time()
        self.start = _dt.datetime.now(_dt.timezone.utc).isoformat()

    def log(self, n_questions=None, per_question_ms=None, extra=None):
        wall = time.time() - self.t0
        g = gpu_info()
        ngpu = max(1, len(g["gpus"]))
        rec = {"script": self.script, "job": self.job, "start_utc": self.start,
               "end_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(), "wall_s": round(wall, 2),
               "gpu_hours": round(wall * ngpu / 3600, 4), "gpu": g, "n_questions": n_questions,
               "amortised_ms_per_question": round(1000 * wall / n_questions, 2) if n_questions else None}
        if per_question_ms:
            import numpy as np
            v = np.asarray(per_question_ms, float)
            rec["per_question_ms"] = {"mean": float(v.mean()), "median": float(np.median(v)), "p90": float(np.quantile(v, .9)),
                                      "max": float(v.max()), "n": int(len(v))}
        if extra:
            rec.update(extra)
        log = json.load(open(TIMING)) if os.path.exists(TIMING) else []
        log.append(rec)
        tmp = TIMING + ".tmp"
        json.dump(log, open(tmp, "w"), indent=1)
        os.replace(tmp, TIMING)
        print(f"[timing] {self.script} {self.job}: {wall:.1f}s, {rec['gpu_hours']} GPU-h", flush=True)
        return rec


# ------------------------------------------------------------------ one model per process (vLLM keeps GPU memory)
def per_model(argv, keys, flag="--only"):
    """Without `--only X`: re-launch this script once per key. With it: return the key to run."""
    if flag in argv:
        return argv[argv.index(flag) + 1]
    rc = 0
    for k in keys:
        r = subprocess.run([sys.executable, "-u", argv[0], *argv[1:], flag, k], env={**os.environ, "PYTHONPATH": KIT})
        if r.returncode:
            print(f"!! {k} exited with {r.returncode}; continuing (re-run to resume)", flush=True)
            rc = r.returncode
    sys.exit(rc)


def drop_model_cache(hf_id, min_free_gb=80.0):
    """Delete a finished model's weights when free disk falls below min_free_gb (the index needs ~100 GB)."""
    import shutil

    try:
        if shutil.disk_usage(os.environ.get("HF_HOME", "/")).free / 1e9 >= min_free_gb:
            return
        from huggingface_hub.constants import HF_HUB_CACHE
        d = os.path.join(HF_HUB_CACHE, "models--" + hf_id.replace("/", "--"))
        shutil.rmtree(d, ignore_errors=True)
        print(f"(freed disk: removed {hf_id})", flush=True)
    except Exception:  # noqa: BLE001
        pass


def load_llm(hf_id, gpu_mem=0.80, **kw):
    if MOCK:
        import mock
        return mock.llm(hf_id)
    from wts.llm import gpu_dtype, load_backend
    return load_backend("vllm", hf_id, fallback=False, dtype=gpu_dtype(), gpu_memory_utilization=gpu_mem, **kw)


def device():
    return "cpu" if MOCK else "cuda"


if MOCK:                                       # swap the e5 encoder and data paths before any script uses them
    import mock as _mock
    _mock.install()
