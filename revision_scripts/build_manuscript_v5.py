"""Build SEARCHCAL manuscript v5 from v4 as tracked changes (CLEAN=1: same edits, no revision marks).

Paths are those of the build machine: v4 is read from manuscript/, the unpacked copy goes to /tmp/v5/un, and the
run-merging helper comes from the docx tooling used there. Every number in the new text comes from
revision_outputs/r3_gpu_summary.json, r3_cpu_summary.json and revision_outputs/tables/r3g_*.
import re, sys, html, os

DOC = "/tmp/v5/un/word/document.xml"
AUTH = 'w:author="Bhaskar Gurram" w:date="2026-12-20T00:00:00Z"'
import zipfile, shutil, subprocess
shutil.rmtree("/tmp/v5/un", ignore_errors=True)
zipfile.ZipFile("/home/claude/searchcal-benchmark/manuscript/SEARCHCAL_manuscript_IPM_v4.docx").extractall("/tmp/v5/un")
subprocess.run(["python3", "/mnt/skills/public/docx/scripts/merge_runs.py", "/tmp/v5/un/"], check=True, capture_output=True)
x = open(DOC, encoding="utf8").read()
_id = [9000]


def nid():
    _id[0] += 1
    return str(_id[0])


def esc(s):
    return html.escape(s, quote=False)


def run(text, rpr=""):
    return f'<w:r>{rpr}<w:t xml:space="preserve">{esc(text)}</w:t></w:r>'


CLEAN = bool(os.environ.get("CLEAN"))


def ins_run(text, rpr=""):
    if CLEAN:
        return run(text, rpr)
    return f'<w:ins w:id="{nid()}" {AUTH}>{run(text, rpr)}</w:ins>'


def del_run(text, rpr=""):
    if CLEAN:
        return ""
    return (f'<w:del w:id="{nid()}" {AUTH}><w:r>{rpr}'
            f'<w:delText xml:space="preserve">{esc(text)}</w:delText></w:r></w:del>')


def replace(old, new):
    """Tracked replacement of `old` (must sit inside one <w:t>) by `new`."""
    global x
    eo = esc(old)
    n = x.count(eo)
    assert n == 1, (n, old[:80])
    p = x.find(eo)
    rs = max(x.rfind("<w:r>", 0, p), x.rfind("<w:r ", 0, p))
    re_ = x.find("</w:r>", p) + len("</w:r>")
    r = x[rs:re_]
    m = re.fullmatch(r'<w:r(?: [^>]*)?>(<w:rPr/>|<w:rPr>.*?</w:rPr>)?<w:t(?: [^>]*)?>(.*)</w:t></w:r>', r, re.S)
    assert m and "<w:t" not in m.group(2), r[:200]
    rpr, t = m.group(1) or "", m.group(2)
    i = t.find(eo)
    pre, post = t[:i], t[i + len(eo):]
    out = ""
    if pre:
        out += f'<w:r>{rpr}<w:t xml:space="preserve">{pre}</w:t></w:r>'
    if old:
        out += del_run(old, rpr)
    if new:
        out += ins_run(new, rpr)
    if post:
        out += f'<w:r>{rpr}<w:t xml:space="preserve">{post}</w:t></w:r>'
    x = x[:rs] + out + x[re_:]


def para_end_after(text):
    eo = esc(text)
    assert x.count(eo) == 1, text
    return x.find("</w:p>", x.find(eo)) + len("</w:p>")


def new_par(text, style="922", bold_prefix=None, keep_next=False):
    kn = '<w:keepNext w:val="true"/><w:spacing w:after="60" w:before="160"/>' if keep_next else ""
    ppr = f'<w:pPr><w:pStyle w:val="{style}"/>{kn}<w:rPr><w:ins w:id="{nid()}" {AUTH}/></w:rPr></w:pPr>'
    body = ""
    if bold_prefix:
        body += ins_run(bold_prefix, "<w:rPr><w:b/></w:rPr>")
    # allow *italic* spans? keep plain
    body += ins_run(text)
    return f"<w:p>{ppr}{body}</w:p>"


def cell(text, width, header=False, align="left", keep=True):
    shd = '<w:shd w:val="clear" w:color="1f3a5f" w:fill="1f3a5f"/>' if header else ""
    rpr = '<w:rPr><w:b/><w:color w:val="ffffff"/></w:rPr>' if header else ""
    return (f'<w:tc><w:tcPr>{shd}<w:tcBorders/><w:tcW w:w="{width}" w:type="dxa"/><w:vAlign w:val="center"/></w:tcPr>'
            f'<w:p><w:pPr><w:pStyle w:val="923"/>{"<w:keepNext/>" if keep else ""}<w:jc w:val="{align}"/><w:rPr><w:ins w:id="{nid()}" {AUTH}/></w:rPr></w:pPr>'
            f'{ins_run(text, rpr)}</w:p></w:tc>')


TBLPR = re.search(r'<w:tblPr>.*?</w:tblPr>', x[x.find(esc("Accuracy under hard caps on search calls")):], re.S).group(0)


def table(header, rows, widths):
    assert all(len(r) == len(header) for r in rows)
    tp = re.sub(r'<w:tblInd [^>]*/>', '<w:tblInd w:w="0" w:type="dxa"/>', TBLPR)
    tp = re.sub(r'<w:tblW [^>]*/>', f'<w:tblW w:w="{sum(widths)}" w:type="dxa"/>', tp).replace("<w:tblLook", '<w:tblLayout w:type="fixed"/><w:tblLook')
    g = "".join(f'<w:gridCol w:w="{w}"/>' for w in widths)
    out = f"<w:tbl>{tp}<w:tblGrid>{g}</w:tblGrid>"
    out += f'<w:tr><w:trPr><w:tblHeader/><w:ins w:id="{nid()}" {AUTH}/></w:trPr>'
    out += "".join(cell(h, w, True, "left" if i == 0 else "center") for i, (h, w) in enumerate(zip(header, widths)))
    out += "</w:tr>"
    for k, r in enumerate(rows):
        last = k == len(rows) - 1
        out += f'<w:tr><w:trPr><w:cantSplit/><w:ins w:id="{nid()}" {AUTH}/></w:trPr>'
        out += "".join(cell(c, w, False, "left" if i < 2 and not c[:1].isdigit() and c[:1] not in "+−-–" else "right", keep=not last)
                       for i, (c, w) in enumerate(zip(r, widths)))
        out += "</w:tr>"
    return out + "</w:tbl>"


def insert_after(anchor_text, xml_block):
    global x
    p = para_end_after(anchor_text)
    x = x[:p] + xml_block + x[p:]


# ---------------------------------------------------------------- Abstract
replace("but none exceeds always-retrieve (+0.1 to −5.0 points).",
        "but none exceeds always-retrieve (+0.1 to −5.0 points), and adding post-retrieval query-performance "
        "scores narrows but does not close that gap.")
replace("rather than their training retrieval stacks.",
        "rather than their training retrieval stacks; over-search persisted when three of them were re-run with an "
        "explicit permission to answer directly (OSR 0.96–1.00) or with BM25. On one A100 with a local index, "
        "gating saved little latency because retrieval took about 40 ms of a 163 ms single-call answer.")

# ---------------------------------------------------------------- 2.4
replace("the study of Dong et al. measures latency, which SEARCHCAL does not.",
        "the study of Dong et al. measures latency across budgets, which SEARCHCAL measures only per question on "
        "one GPU (Section 6.9).")
replace("with real latency measurements, which we do not have.",
        "with real latency measurements; ours are limited to seven policies timed on one GPU.")

# ---------------------------------------------------------------- 5.5
replace("and we did not run the native-retriever check.",
        "and we did not run the native-retriever check; Section 6.9 instead re-runs three agents with BM25 and with "
        "an explicit permission to answer without searching.")

# ---------------------------------------------------------------- Table 5
replace("Holds for these checkpoints and this retriever; native-retriever check not run",
        "Holds for these checkpoints and this retriever, and under a direct-answer instruction and BM25 for three "
        "agents (Section 6.9); native stacks not run")
# two new claim rows, copied from the last row of Table 5
p_last = x.find(esc("Harm estimates carry wide uncertainty"))
rs = x.rfind("<w:tr>", 0, p_last)
re_ = x.find("</w:tr>", p_last) + len("</w:tr>")
tmpl = x[rs:re_]


def claim_row(texts):
    row = tmpl
    ts = list(re.finditer(r'<w:r>(<w:rPr>(?:(?!</w:rPr>).)*</w:rPr>)?<w:t(?: [^>]*)?>[^<]*</w:t></w:r>', row, re.S))
    assert len(ts) == 3, len(ts)
    for m, t in reversed(list(zip(ts, texts))):
        row = row[:m.start()] + ins_run(t, m.group(1) or "") + row[m.end():]
    row = re.sub(r'w14:paraId="[0-9A-F]+"', "", row)
    row = re.sub(r'<w:p\s*>(?!<w:pPr>)', '<w:p><w:pPr><w:pStyle w:val="923"/><w:jc w:val="left"/></w:pPr>', row)
    row = row.replace("<w:trPr/>", f'<w:trPr><w:ins w:id="{nid()}" {AUTH}/></w:trPr>', 1) if "<w:trPr/>" in row else \
        row.replace("<w:trPr>", f'<w:trPr><w:ins w:id="{nid()}" {AUTH}/>', 1)
    return row


rows_new = claim_row(["Retrieval scores rank gain better than reader signals, but gates using them do not beat always-retrieve",
                      "AUROC 0.65–0.73 for fixable vs. unfixable unknown questions against at most 0.54 for reader signals; best fresh-question gate −0.2 [−1.2, +0.7] points (Table 17)",
                      "Two readers, one dense retriever, post-retrieval scores only"]) + \
    claim_row(["Gating saves little wall-clock time with a local index",
               "0.97–1.45 × the latency of always-retrieve; retrieval is 40 of 163 ms (Table 19)",
               "One A100, one question at a time, 200 questions"])
x = x[:re_] + rows_new + x[re_:]

replace("Sections 6.1–6.8 give the details.", "Sections 6.1–6.9 give the details.")

# ---------------------------------------------------------------- 6.2
replace("Note also that the eight closed-book samples used to form the K/A/U labels and the eight samples used by the "
        "self-consistency gate come from the same generation call (their raw texts were not archived), so a disjoint "
        "4+4 split remains pending a GPU rerun.",
        "The eight closed-book samples that form the K/A/U labels also feed the self-consistency gate. Re-drawing two "
        "independent sets of eight samples (Section 6.9) shows that this overlap inflates the gate's necessity AUROC "
        "by only 0.016 [0.008, 0.025] (Qwen) and 0.019 [0.009, 0.029] (Llama); with disjoint samples it is still "
        "0.85–0.88. Part of the gain AUROC reflects differences between datasets: computed within each dataset and "
        "averaged, it is 0.51–0.59 for the single signals and 0.58–0.63 for the learned gates on the main run.")

# ---------------------------------------------------------------- 6.3
replace("Full-pipeline bootstrap intervals (B = 400 refits) and dataset-cluster intervals are reported in Supplement S8.",
        "Full-pipeline bootstrap intervals (B = 400 refits) and dataset-cluster intervals are reported in Supplement S8. "
        "Refitting each gate on 200 bootstrap resamples of the main run moves its fresh-question call rate with a "
        "standard deviation of 0.035–0.088, and across the eight gates the central 95% of refits lies between −7.6 and "
        "+0.2 points of always-retrieve, so the conclusion does not hinge on one fitted threshold.")

# ---------------------------------------------------------------- 6.7
replace("current search policies are insensitive to retrieval quality,",
        "current search policies are, on average, insensitive to retrieval quality,")
replace("not the reader’s confidence alone.",
        "not the reader’s confidence alone. Section 6.9 refines this at the level of single questions: under BM25 the "
        "trained agents add calls mainly where the gold passage is lost, whereas the step-level methods do not.")
replace("degrading the retriever lowers accuracy without a change in calls.",
        "degrading the retriever lowers accuracy without a change in mean calls.")

# ---------------------------------------------------------------- new 6.9
B = []
B.append(new_par("6.9 GPU follow-up: retrieval scores, agent controls and latency", style="859"))
B.append(new_par(
    "After the main runs we ran four follow-up jobs on one NVIDIA A100-SXM4-80GB (0.91 GPU-hours logged; vLLM 0.34.0, "
    "Pyserini 1.6.0). They re-drew the closed-book samples and repeated retrieval for all main and fresh questions, "
    "re-ran three agents on 600 main questions (100 per dataset), and timed seven policies. The re-runs reproduce the "
    "archived outputs closely but not exactly. Greedy closed-book answers are identical for 95.2% (Qwen) and 94.0% "
    "(Llama) of questions, and their correctness agrees on 99.7% and 99.3%. Re-drawn K/A/U labels agree with the "
    "archived labels (κ 0.86 and 0.80) about as well as two re-drawn sets agree with each other (κ 0.88 and 0.80). "
    "The follow-up used exact instead of compressed E5 search, which returns the same top five passages for 78–79% of "
    "questions, and the agent re-runs reproduce 71–77% of the archived answers word for word at the same aggregate "
    "accuracy (ReSearch 0.465 against 0.465). Every comparison below is therefore made against an arm re-run on the "
    "same machine."))
B.append(new_par(
    "Retrieval-side signals. By Proposition 1 the decision depends on the gain, and the gain depends on whether the "
    "retriever returns usable evidence. We computed eight query-performance predictors from the E5 scores of the first "
    "search: the top-1 score, the margin between the first two scores, the mean and standard deviation of the top-10 "
    "scores, the standard deviation of the top-100 scores, NQC (Shtok et al., 2012) and WIG at depths 5 and 10 (Zhou "
    "and Croft, 2007). Each served as a single-score gate and as extra features of the learned gain gates. These are "
    "post-retrieval signals, so a gate built on them saves reading the passages, not the search itself. Thresholds "
    "were fixed on the main run and applied once to the fresh questions (Table 17)."))
B.append(new_par(
    "Retrieval-score gates and learned gain gates with and without retrieval scores on fresh questions (500 per "
    "dataset and reader; thresholds frozen from the main run). Gain AUROC is computed within each dataset and "
    "averaged; F vs. H is the AUROC for separating, among unknown questions, those one retrieval call fixes from those "
    "it does not. Δ in accuracy points against always-retrieve with 95% dataset-stratified bootstrap intervals; rows "
    "marked D repeat Table 9. The last row of each reader uses the gold answer and is not realisable. ‡ pre-specified "
    "configuration.", style="896", bold_prefix="Table 17. ", keep_next=True))
T17 = [
    ["Qwen", "Top-1 retrieval score", "0.60", "0.71", "0.73", "−0.2 [−1.0, +0.6]"],
    ["Qwen", "SD of top-100 scores", "0.62", "0.71", "0.68", "−1.3 [−2.2, −0.5]"],
    ["Qwen", "Gain, LR, D", "0.61", "0.62", "0.61", "−1.0 [−2.1, 0.0]"],
    ["Qwen", "Gain, LR, D + retrieval scores", "0.68", "0.71", "0.60", "−0.2 [−1.2, +0.7]"],
    ["Qwen", "Gain, GBT ‡, D", "0.62", "0.64", "0.38", "−5.0 [−6.3, −3.7]"],
    ["Qwen", "Gain, GBT ‡, D + retrieval scores", "0.70", "0.72", "0.44", "−2.1 [−3.2, −1.0]"],
    ["Qwen", "Retrieve iff gold in top 5 (bound)", "0.72", "0.82", "0.58", "+1.9 [+1.3, +2.6]"],
    ["Llama", "Top-1 retrieval score", "0.56", "0.65", "0.56", "−3.1 [−4.3, −1.9]"],
    ["Llama", "SD of top-100 scores", "0.59", "0.68", "0.57", "−2.3 [−3.4, −1.2]"],
    ["Llama", "Gain, LR, D", "0.60", "0.56", "0.35", "−5.0 [−6.4, −3.5]"],
    ["Llama", "Gain, LR, D + retrieval scores", "0.65", "0.62", "0.37", "−3.6 [−4.9, −2.2]"],
    ["Llama", "Gain, GBT ‡, D", "0.60", "0.57", "0.44", "−3.7 [−5.1, −2.5]"],
    ["Llama", "Gain, GBT ‡, D + retrieval scores", "0.63", "0.61", "0.46", "−2.7 [−4.0, −1.5]"],
    ["Llama", "Retrieve iff gold in top 5 (bound)", "0.71", "0.81", "0.58", "+2.1 [+1.3, +2.8]"],
]
B.append(table(["Reader", "Gate", "Gain AUROC (within)", "F vs. H AUROC", "Calls", "Δ vs always [95% CI]"],
               T17, [900, 3093, 1300, 1200, 900, 1900]))
B.append(new_par(
    "Retrieval scores separate the unknown questions that one search fixes from those it does not better than any "
    "reader-side signal: the top-1 score and the spread of the top-100 scores reach AUROC 0.65–0.73 across readers "
    "and splits, against at most 0.54 for the signals of Table 7 and 0.58–0.67 for the learned gain gates. Adding the "
    "scores to the learned gain gates raises their within-dataset gain AUROC by 0.04–0.08 and narrows their shortfall "
    "against always-retrieve on fresh questions, to −0.2 [−1.2, +0.7] points for the Qwen logistic gate at 60% of "
    "calls and from −5.0 to −2.1 points for the pre-specified Qwen gate. No single-score or learned gate exceeds "
    "always-retrieve for either reader, and a gate that retrieves only when the gold answer is among the top five "
    "passages, which no deployed system can know, gains just 1.9–2.1 points at 58% of calls. With this retriever and "
    "these readers, the room left for any gate that decides after the first search is therefore small."))
B.append(new_par(
    "Agent controls. Two objections to the over-search finding of Section 6.5 are that the agents were never told they "
    "may answer without searching and that the shared retriever is not the one they were trained with. We re-ran "
    "ReSearch, R1-Searcher and StepSearch on the 600 questions with the released prompt, with the same prompt plus an "
    "explicit permission to answer directly when confident, and with BM25 in place of E5 (Table 18)."))
B.append(new_par(
    "Agents re-run on 600 main questions (100 per dataset) on the same machine. Answered without search is the share "
    "of questions with no call; OSR uses each agent's own K labels. Δ against the E5 re-run with 95% paired bootstrap "
    "intervals.", style="896", bold_prefix="Table 18. ", keep_next=True))
T18 = [
    ["ReSearch", "E5, released prompt", "0.465", "2.90", "0.0%", "1.00", "–", "–"],
    ["ReSearch", "E5, direct answer allowed", "0.467", "2.35", "0.7%", "0.97", "+0.2 [−2.7, +2.8]", "−0.55 [−0.64, −0.47]"],
    ["ReSearch", "BM25", "0.388", "4.03", "0.0%", "1.00", "−7.7 [−11.3, −4.2]", "+1.13 [+0.98, +1.29]"],
    ["R1-Searcher", "E5, released prompt", "0.422", "2.17", "2.3%", "0.97", "–", "–"],
    ["R1-Searcher", "E5, direct answer allowed", "0.433", "2.09", "4.0%", "0.96", "+1.2 [−1.0, +3.3]", "−0.07 [−0.14, −0.01]"],
    ["R1-Searcher", "BM25", "0.422", "2.28", "2.3%", "0.97", "0.0 [−3.5, +3.3]", "+0.12 [+0.04, +0.20]"],
    ["StepSearch", "E5, released prompt", "0.403", "2.11", "0.0%", "1.00", "–", "–"],
    ["StepSearch", "E5, direct answer allowed", "0.418", "2.01", "0.0%", "1.00", "+1.5 [−0.8, +3.8]", "−0.10 [−0.14, −0.06]"],
    ["StepSearch", "BM25", "0.370", "2.13", "0.0%", "1.00", "−3.3 [−7.2, +0.3]", "+0.02 [−0.02, +0.07]"],
]
B.append(table(["Agent", "Arm", "Acc", "Calls", "Answered without search", "OSR", "ΔAcc (points)", "ΔCalls"],
               T18, [1250, 2150, 700, 700, 1150, 650, 1350, 1343]))
B.append(new_par(
    "The permission does not change the behaviour that matters. Every agent still searches on 96–100% of the "
    "questions it knows, and at most 4% of questions are answered without a search. ReSearch makes 0.55 fewer calls "
    "per question and the other two 0.07–0.10 fewer, with no detectable change in accuracy. With BM25, ReSearch loses "
    "7.7 points and makes 1.13 more calls, StepSearch loses 3.3 points, and R1-Searcher is unchanged. R1-Searcher's "
    "own training stack (BGE-large over a 2019 KILT Wikipedia) was not built, so BM25 is an alternative retriever "
    "here, not a native-retriever test."))
B.append(new_par(
    "Retriever quality at the question level. For the retriever substitutions of Section 6.7 (2,000 questions, 500 "
    "each from NQ, HotpotQA, MuSiQue and PopQA) we recorded whether any retrieved passage contained a gold answer. "
    "BM25 loses a gold passage that E5 had found for 15–18% of questions. The trained agents respond to this: their "
    "calls rise by 0.41–0.67 on those questions against 0.12–0.14 on the rest (Search-R1 0.67 against 0.13, "
    "R1-Searcher 0.48 against 0.12, HiPRAG 0.41 against 0.14; Spearman ρ between gold loss and added calls 0.14–0.19), "
    "and the prompted agent by 0.63 against 0.20. IRCoT and FLARE instead make fewer calls when the gold passage is "
    "lost (ρ −0.07 to −0.13), and under the degraded E5 retriever no policy shows a positive association (ρ −0.13 to "
    "+0.03). Losing the gold passage predicts the loss of accuracy (ρ 0.30–0.65). The near-zero change in mean calls "
    "reported in Section 6.7 therefore hides a weak, retriever-specific response in the trained agents."))
B.append(new_par(
    "Label checks. With the samples re-drawn, the self-consistency result of Section 6.2 survives disjoint sampling: "
    "its necessity AUROC is 0.85–0.88, and its gate's advantage over a matched random gate changes by at most 0.7 "
    "points. Rebuilding the K/A/U labels with whole-word matching changes few labels (κ 0.98 and 0.97 against the "
    "cover-match labels) and leaves OSR, USR and RH of the reader policies nearly unchanged. HR(θ) with whole-word "
    "labels and whole-word answers is 0.246 [0.18, 0.31] for Qwen and 0.285 [0.19, 0.38] for Llama, against 0.236 and "
    "0.257 under cover match. Scoring whole-word answers against cover-match labels would instead give 0.278 and "
    "0.355, an artefact of mixing two matching rules."))
B.append(new_par(
    "Latency. Calls are a proxy for cost, so we timed seven policies on 200 fresh questions, one question at a time, "
    "with the Qwen reader (Search-R1 with its own checkpoint) on the same GPU and a local exact index (Table 19)."))
B.append(new_par(
    "Latency per question (milliseconds; 200 fresh questions, batch size 1, one A100-SXM4-80GB). Draft is the "
    "closed-book generation a gate needs before deciding. × always is the mean latency relative to always-retrieve.",
    style="896", bold_prefix="Table 19. ", keep_next=True))
T19 = [
    ["Closed book", "60 [58, 63]", "54", "0", "0", "0.00", "0.37"],
    ["Mean-log-probability gate", "157 [147, 169]", "151", "60", "32", "0.82", "0.97"],
    ["Always retrieve (1 call)", "163 [155, 172]", "144", "0", "40", "1.00", "1.00"],
    ["Learned necessity gate", "236 [226, 247]", "227", "146", "25", "0.78", "1.45"],
    ["IRCoT", "1,265 [1,183, 1,351]", "1,176", "0", "147", "3.67", "7.77"],
    ["Search-R1", "1,981 [1,861, 2,097]", "1,940", "0", "100", "2.54", "12.16"],
    ["FLARE (θ = 0.5)", "2,097 [1,894, 2,294]", "1,837", "0", "66", "1.69", "12.87"],
]
B.append(table(["Policy", "Mean [95% CI]", "Median", "Draft", "Retrieval", "Calls", "× always"],
               T19, [2593, 1900, 900, 800, 1000, 800, 1300]))
B.append(new_par(
    "Always-retrieve takes 163 ms per question, of which retrieval is 40 ms. The mean-log-probability gate takes "
    "157 ms (0.97 of always-retrieve) because its frozen threshold searches on 82% of these questions and its draft "
    "costs as much as the retrieval it saves; the learned necessity gate takes 236 ms (1.45) because its features need "
    "a full draft. Multi-step policies cost an order of magnitude more, IRCoT 1.27 s, Search-R1 1.98 s and FLARE 2.10 s, "
    "and 88–97% of that time is generation, not retrieval. With a fast local index, then, a gate saves little or no "
    "time; its case rests on the price of a call where search is remote, rate-limited or metered."))
insert_after("read HiPRAG’s cover-match accuracy as an upper bound.", "".join(B))

# ---------------------------------------------------------------- 7.1
replace("Combining them with reader self-knowledge is the most direct route we see to estimating the gain p1 − p0 in Proposition 1.",
        "Combining them with reader self-knowledge is the most direct route we see to estimating the gain p1 − p0 in "
        "Proposition 1. Section 6.9 takes a first step: post-retrieval scores rank gain better than any reader-side "
        "signal (AUROC up to 0.73 among unknown questions) and narrow the gap to always-retrieve without closing it. "
        "With a local index, retrieval took about 40 ms per question, so the practical case for a gate is the price of "
        "a call when search is remote or metered, not latency.")

# ---------------------------------------------------------------- 7.4
replace("Even gates trained on the gain reach an AUROC of only 0.69.",
        "Even gates trained on the gain reach an AUROC of only 0.69, and about 0.73 when post-retrieval scores are added "
        "(Section 6.9).")

# ---------------------------------------------------------------- 8
replace("Agents other than Search-R1 were not run with their native retrievers; a native-retriever comparison is "
        "scripted but was not run, so claims are restricted to these seven checkpoints under a shared retriever.",
        "Agents other than Search-R1 were not run with their native retrievers. Three were re-run with BM25 as an "
        "alternative retriever and with a direct-answer instruction (Section 6.9), which left their over-search "
        "unchanged, but claims remain restricted to these seven checkpoints under a shared retriever.")
replace("but two independent eight-sample labellings agree only with κ 0.74–0.82.",
        "but two independent eight-sample labellings agree only with κ 0.74–0.82 (0.80–0.88 in the later re-draw of "
        "Section 6.9).")
replace("We report calls and tokens but did not measure latency or retrieval cost. The number of calls is a proxy for "
        "cost, and a measured account of latency would need all agents run on the same dedicated hardware.",
        "Latency was measured for seven policies only, one question at a time on one A100 with a local exact index "
        "(Section 6.9). It does not cover batched serving, remote search APIs or the other agents, so calls and tokens "
        "remain the cost measures for the main comparisons.")

# ---------------------------------------------------------------- 9
replace("which is the quantity that Proposition 1 says the decision depends on.",
        "which is the quantity that Proposition 1 says the decision depends on. Scores from the first retrieval rank "
        "gain better (AUROC up to 0.73 among unknown questions) but still leave every gate at or below always-retrieve.")
replace("Policies do not change their calls when the retriever gets worse.",
        "Policies barely change their mean calls when the retriever gets worse; only the trained agents add calls where "
        "the gold passage is lost.")
replace("five of seven RL agents evaluated under a shared rather than native retriever, and no measured wall-clock latency.",
        "five of seven RL agents evaluated under a shared rather than native retriever, and latency measured on one GPU "
        "for seven policies only.")
replace("entails non-trivial inference compute;",
        "entails non-trivial inference compute (the GPU follow-up of Section 6.9 alone logged 0.91 A100-hours);")

# ---------------------------------------------------------------- Declarations
replace("and the CPU revision bundle are available at",
        "the CPU revision analyses and the outputs of the GPU follow-up are available at")
replace("(branch ipm-cpu-revision, commit f07fadc)",
        "(release v1.0.1-ipm, archived on Zenodo [DOI to be inserted]; the GPU follow-up of Section 6.9 is in commit "
        "61beb0b)")

# ---------------------------------------------------------------- References: Zhou and Croft (2007)
anchor = "Kulkarni, A., Callan, J., 2015."
# find the last reference paragraph starting with Z to place alphabetically: before "Zhou, M., Tang, J."
p = x.find(esc("Zhou, M., Tang, J., Zeng, W., Zhao, X., 2026."))
assert p > 0
ps = x.rfind("<w:p ", 0, p)
ppr = re.search(r"<w:pPr>.*?</w:pPr>", x[ps:p], re.S).group(0)
ppr_ins = ppr.replace("<w:rPr/>", f'<w:rPr><w:ins w:id="{nid()}" {AUTH}/></w:rPr>') if "<w:rPr/>" in ppr else \
    ppr.replace("</w:pPr>", f'<w:rPr><w:ins w:id="{nid()}" {AUTH}/></w:rPr></w:pPr>')
ref = ("Zhou, Y., Croft, W. B., 2007. Query performance prediction in web search environments. In: Proceedings of the "
       "30th Annual International ACM SIGIR Conference on Research and Development in Information Retrieval, "
       "pp. 543–550. https://doi.org/10.1145/1277741.1277835")
x = x[:ps] + f"<w:p>{ppr_ins}{ins_run(ref)}</w:p>" + x[ps:]

if CLEAN:  # drop paragraph/row insertion marks
    x = re.sub(r'<w:ins w:id="\d+" ' + re.escape(AUTH) + '/>', '', x)
    x = x.replace("<w:rPr></w:rPr>", "<w:rPr/>").replace("<w:trPr></w:trPr>", "<w:trPr/>")
    assert "<w:ins " not in x and "<w:del " not in x
open(DOC, "w", encoding="utf8").write(x)
print("ok; last id", _id[0])
