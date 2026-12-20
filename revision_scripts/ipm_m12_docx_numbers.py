#!/usr/bin/env python3
"""M12: check the numbers printed in the Word manuscript's Tables 6, 8, 9 and 11 against the recomputed outputs.

Point estimates must match at the printed precision. Bootstrap interval ends may differ by one unit in the last
printed digit (resampling seeds and counts are not printed in the manuscript); larger differences are mismatches.

usage: python ipm_m12_docx_numbers.py MANUSCRIPT.docx OUT_DIR
writes OUT_DIR/tables/m12_docx_number_check.csv and prints mismatches
"""
import os
import re
import sys

import docx
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ipm_common as C  # noqa: E402

DOC, OUT = sys.argv[1:3]
TAB = os.path.join(OUT, "tables")
D = docx.Document(DOC)
NUM = r"[−-]?\d+\.\d+|[−-]?\d+"


def nums(s):
    return [float(x.replace("−", "-")) for x in re.findall(NUM, s.replace("+", ""))]


def find_table(header_start):
    for t in D.tables:
        if t.rows[0].cells[0].text.strip().startswith(header_start) and len(t.rows) > 3:
            yield t


checks = []


def chk(table, row, col, printed, expected, dp, kind="point"):
    if expected is None or (isinstance(expected, float) and not np.isfinite(expected)):
        checks.append({"table": table, "row": row, "column": col, "printed": printed, "expected": np.nan, "status": "no reference"})
        return
    exp_r = round(expected, dp)
    tol = 10 ** -dp * (1.0001 if kind == "ci" else 0.5001)
    ok = abs(printed - expected) <= tol
    checks.append({"table": table, "row": row, "column": col, "printed": printed, "expected": round(expected, dp + 2),
                   "expected_rounded": exp_r, "status": "ok" if ok else "MISMATCH", "kind": kind})


S3 = pd.read_csv(os.path.join(OUT, "s3_main_metrics_with_ci.csv"))
RM = pd.read_csv(os.path.join(OUT, "s3_random_matched_10seeds.csv"))
LB = pd.read_csv(os.path.join(TAB, "m1_leaderboard_by_metric.csv"))
HR = pd.read_csv(os.path.join(TAB, "m1_table11_harm_rates_by_metric.csv"))
FT = pd.read_csv(os.path.join(TAB, "m1_table9_fresh_gates_by_metric.csv"))
HOLM = pd.read_csv(os.path.join(OUT, "s3_learned_superiority_holm.csv"))

# ------------------------------------------------------------------ Table 6
T6NAME = {"Closed book": "closed_book", "Always retrieve (1 call)": "single_rag", "IRCoT": "ircot", "FLARE": "flare@0.5",
          "DRAGIN-lite": "dragin_lite@1.0", "Prompted agent": "prompted_searchr1", "Adaptive-RAG router": "adaptive_rag(router)",
          "Verbal-confidence gate": "gate:verbal_conf", "Mean-logprob gate": "gate:mean_logprob",
          "Self-consistency gate": "gate:consistency", "Probe gate": "gate:probe", "Learned gate, gain, GBT, D": "learned:g:hgb:D",
          "Learned gate, necessity, LR, D": "learned:n:lr:D", "Oracle gate [privileged ceiling]": "gate:oracle"}
AGN = {v: k for k, v in C.AGENT_NAME.items()}
t6 = next(t for t in D.tables if t.rows[0].cells[0].text.strip() == "Method" and "Accuracy" in t.rows[0].cells[1].text)
model = None
for r in t6.rows[1:]:
    cells = [c.text.strip() for c in r.cells]
    name = re.sub(r"\s+", " ", cells[0])
    if name.startswith("Reader Qwen"):
        model = "qwen2.5-7b-it"
        continue
    if name.startswith("Reader Llama"):
        model = "llama3.1-8b-it"
        continue
    if name.startswith("Released checkpoint"):
        continue
    v = [nums(c) for c in cells[1:]]
    if not v[0]:
        continue
    if name.startswith("Random gate"):
        x = RM[(RM.model == model) & (RM.matched_to == "gate:mean_logprob")].iloc[0]
        chk("Table 6", name + f" [{model}]", "Accuracy", v[0][0], x.acc_mean, 3)
        chk("Table 6", name + f" [{model}]", "Calls", v[3][0], x.rate, 2)
        continue
    if name in T6NAME and model:
        x = S3[(S3.model == model) & (S3.policy == T6NAME[name])].iloc[0]
        ref = {"acc": x.acc, "lo": x.acc_lo, "hi": x.acc_hi, "single": x.single, "multi": x.multi, "calls": x.calls, "osr": x.osr,
               "usr": x.usr, "rh": x.rh}
    elif name in AGN:
        x = LB[LB.model == AGN[name]].iloc[0]
        ref = {"acc": x.acc_cover, "lo": x.acc_cover_lo, "hi": x.acc_cover_hi, "single": x.single_cover, "multi": x.multi_cover,
               "calls": x.calls, "osr": x.osr, "usr": x.usr, "rh": x.rh_cover}
    else:
        checks.append({"table": "Table 6", "row": name, "column": "-", "status": "row not mapped"})
        continue
    row = name + (f" [{model}]" if name in T6NAME else "")
    chk("Table 6", row, "Accuracy", v[0][0], ref["acc"], 3)
    if len(v[0]) >= 3:
        chk("Table 6", row, "CI low", v[0][1], ref["lo"], 2, "ci")
        chk("Table 6", row, "CI high", v[0][2], ref["hi"], 2, "ci")
    for j, k in enumerate(["single", "multi", "calls", "osr", "usr", "rh"], start=1):
        if v[j]:
            chk("Table 6", row, k, v[j][0], ref[k], 2)

# ------------------------------------------------------------------ Table 8 (acc, calls, Holm p)
t8 = next(t for t in D.tables if t.rows[0].cells[0].text.strip() == "Reader" and "p (Holm" in " ".join(c.text for c in t.rows[0].cells))
G8 = {("Necessity", "LR"): "learned:n:lr:D", ("Necessity", "GBT"): "learned:n:hgb:D", ("Gain", "LR"): "learned:g:lr:D",
      ("Gain", "GBT"): "learned:g:hgb:D"}
for r in t8.rows[1:]:
    c = [x.text.strip() for x in r.cells]
    m = "qwen2.5-7b-it" if c[0].startswith("Qwen") else "llama3.1-8b-it"
    key = (c[1].split(",")[0].strip(), c[1].split(",")[1].split()[0].strip())
    pol = G8[key]
    x = S3[(S3.model == m) & (S3.policy == pol)].iloc[0]
    h = HOLM[(HOLM.model == m) & (HOLM.gate == pol)].iloc[0]
    row = f"{c[0]} {c[1]}"
    chk("Table 8", row, "Acc", nums(c[2])[0], x.acc, 3)
    chk("Table 8", row, "Calls", nums(c[3])[0], x.calls, 2)
    chk("Table 8", row, "Delta vs random (pts)", nums(c[4])[0], 100 * h["diff"], 1)
    chk("Table 8", row, "p Holm 24", nums(c[5])[0], h.p_sup_holm_learned24, 3)

# ------------------------------------------------------------------ Table 9
t9 = next(t for t in D.tables if t.rows[0].cells[0].text.strip() == "Reader" and "Calls CV" in " ".join(c.text for c in t.rows[0].cells))
G9 = {("Gain", "GBT"): "Gain, GBT (pre-specified)", ("Gain", "LR"): "Gain, LR", ("Necessity", "GBT"): "Necessity, GBT",
      ("Necessity", "LR"): "Necessity, LR"}
for r in t9.rows[1:]:
    c = [x.text.strip() for x in r.cells]
    rd = "Qwen2.5-7B-Instruct" if c[0].startswith("Qwen") else "Llama-3.1-8B-Instruct"
    parts = re.sub(r"[‡,]", " ", c[1]).split()
    key = (parts[0], parts[1])
    x = FT[(FT.reader == rd) & (FT.gate == G9[key]) & (FT.metric == "cover")].iloc[0]
    row = f"{c[0]} {c[1]}"
    a = nums(c[2])
    chk("Table 9", row, "Acc", a[0], x.acc, 3)
    chk("Table 9", row, "Acc CI low", a[1], x.acc_lo, 3, "ci")
    chk("Table 9", row, "Acc CI high", a[2], x.acc_hi, 3, "ci")
    cc = nums(c[3])
    # the "CV" rate printed in Table 9 is the nested-CV rate of Table 8 (the frozen gate's own OOF rate is in m7 outputs)
    chk("Table 9", row, "Calls CV (nested, Table 8)", cc[0], S3[(S3.model == ("qwen2.5-7b-it" if rd.startswith("Qwen") else "llama3.1-8b-it"))
                                                              & (S3.policy == {v: k for k, v in {"learned:g:hgb:D": "Gain, GBT (pre-specified)", "learned:g:lr:D": "Gain, LR", "learned:n:hgb:D": "Necessity, GBT", "learned:n:lr:D": "Necessity, LR"}.items()}[G9[key]])].calls.iloc[0], 2)
    chk("Table 9", row, "Calls fresh", cc[1], x.calls_fresh, 2)
    d = nums(c[4])
    chk("Table 9", row, "Delta vs always", d[0], x.d_vs_always_pts, 1)
    chk("Table 9", row, "Delta vs always CI low", d[1], x.d_vs_always_lo, 1, "ci")
    chk("Table 9", row, "Delta vs always CI high", d[2], x.d_vs_always_hi, 1, "ci")
    chk("Table 9", row, "Rand. matched", nums(c[5])[0], x.random_matched_exact, 3)
    d = nums(c[6])
    chk("Table 9", row, "Delta vs random", d[0], x.d_vs_random_pts, 1)
    chk("Table 9", row, "Delta vs random CI low", d[1], x.d_vs_random_lo, 1, "ci")
    chk("Table 9", row, "Delta vs random CI high", d[2], x.d_vs_random_hi, 1, "ci")

# ------------------------------------------------------------------ Table 11 (point and question CI)
t11 = next(t for t in D.tables if t.rows[0].cells[0].text.strip() == "Quantity")
for r in t11.rows[1:]:
    c = [re.sub(r"\s+", " ", x.text.strip()) for x in r.cells]
    v = nums(c[1]) if len(c) > 1 else []
    if not v:
        continue
    nm = c[0]
    if nm.startswith("HR(θ)") or nm.startswith("Single retrieval call"):
        who = "Qwen2.5-7B-Instruct" if "Qwen" in nm else "Llama-3.1-8B-Instruct"
        x = HR[(HR.quantity == "HR(theta)") & (HR.who == who) & (HR.metric == "cover")].iloc[0]
    else:
        x = HR[(HR.quantity == "RH(pi)") & (HR.who == nm) & (HR.metric == "cover")]
        if not len(x):
            checks.append({"table": "Table 11", "row": nm, "column": "-", "status": "row not mapped"})
            continue
        x = x.iloc[0]
    chk("Table 11", nm, "Point", v[0], x.point, 3)
    q = nums(c[2])
    if len(q) == 2:
        chk("Table 11", nm, "Question CI low", q[0], x.ci_lo, 3, "ci")
        chk("Table 11", nm, "Question CI high", q[1], x.ci_hi, 3, "ci")

CK = pd.DataFrame(checks)
C.save_table(CK, TAB, "m12_docx_number_check")
mm = CK[CK.status != "ok"]
print(f"{len(CK)} numbers checked; {int((CK.status == 'ok').sum())} ok; {len(mm)} not ok")
print(mm.to_string())
C.jdump({"docx": os.path.basename(DOC), "checked": len(CK), "ok": int((CK.status == "ok").sum()),
         "not_ok": mm.to_dict("records")}, os.path.join(OUT, "m12_docx_check_summary.json"))
