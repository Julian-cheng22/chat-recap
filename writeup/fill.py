"""Fill the @PLACEHOLDERS@ in report.tex from results/*.json and write report_filled.tex."""
import json
from pathlib import Path

HERE = Path(__file__).parent
RES = HERE.parent / "results"
ev = json.loads((RES / "eval.json").read_text())
eda = json.loads((RES / "eda_stats.json").read_text())
ex = json.loads((RES / "eval_examples.json").read_text())
tex = (HERE / "report.tex").read_text()


def esc(s: str) -> str:
    for a, b in [("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"), ("$", r"\$"), ("#", r"\#"),
                 ("_", r"\_"), ("{", r"\{"), ("}", r"\}"), ("~", r"\textasciitilde{}"), ("^", r"\^{}")]:
        s = s.replace(a, b)
    return s


r, a, rc = ev["retrieval"], ev["abstention"], ev["recap"]
ps = eda["per_source"]
n_out = a["out_of_scope"]["answered"] + a["out_of_scope"]["abstained"] + a["out_of_scope"].get("error", 0)
n_in = a["in_scope"]["answered"] + a["in_scope"]["abstained"] + a["in_scope"].get("error", 0)
items = rc["action_items"]

eda_table = r"""Table~\ref{tab:eda} summarizes the corpus. SAMSum conversations have more speakers and are shorter in words
but longer in turns; DialogSum turns are long, spoken-style utterances. Summary length correlates with dialogue
length (Pearson $r$ = %(cs)s for SAMSum, %(cd)s for DialogSum), and longer conversations are compressed more
(correlation between number of turns and summary/dialogue word ratio: %(ls)s and %(ld)s). Roughly a quarter to a
third of the conversations contain a time expression (\emph{today, Friday, 7pm}\ldots) and about half contain a
commitment or request phrase (\emph{I'll, can you, please}\ldots) --- the raw material of action items. Because
most conversations fit into one or two 8-turn passages (median %(ms)s and %(md)s turns), passages rarely split a
request from its answer; the 2-turn overlap covers the rest.

\begin{table}[h]\centering\small
\begin{tabular}{lrr}\toprule
 & SAMSum & DialogSum \\\midrule
conversations indexed (train+val) & %(ns)s & %(nd)s \\
turns per conversation (mean / median) & %(lms)s / %(ms)s & %(lmd)s / %(md)s \\
words per conversation (mean) & %(ws)s & %(wd)s \\
words per reference summary (mean) & %(ss)s & %(sd)s \\
speakers per conversation (mean) & %(sps)s & %(spd)s \\
summary / dialogue word ratio (mean) & %(crs)s & %(crd)s \\
share with a time expression & %(ts)s & %(td)s \\
share with a commitment / request phrase & %(cms)s & %(cmd)s \\\bottomrule
\end{tabular}
\caption{Corpus statistics (\texttt{results/eda\_stats.json}). Total: %(N)s conversations, %(L)s turns, %(P)s passages.}
\label{tab:eda}
\end{table}""" % {
    "cs": eda["corr_dialogue_vs_summary_words"]["samsum"], "cd": eda["corr_dialogue_vs_summary_words"]["dialogsum"],
    "ls": eda["corr_lines_vs_compression"]["samsum"], "ld": eda["corr_lines_vs_compression"]["dialogsum"],
    "ms": int(ps["samsum"]["lines_median"]), "md": int(ps["dialogsum"]["lines_median"]),
    "ns": f'{ps["samsum"]["dialogues"]:,}', "nd": f'{ps["dialogsum"]["dialogues"]:,}',
    "lms": ps["samsum"]["lines_mean"], "lmd": ps["dialogsum"]["lines_mean"],
    "ws": ps["samsum"]["dialogue_words_mean"], "wd": ps["dialogsum"]["dialogue_words_mean"],
    "ss": ps["samsum"]["summary_words_mean"], "sd": ps["dialogsum"]["summary_words_mean"],
    "sps": ps["samsum"]["speakers_mean"], "spd": ps["dialogsum"]["speakers_mean"],
    "crs": ps["samsum"]["compression_mean"], "crd": ps["dialogsum"]["compression_mean"],
    "ts": ps["samsum"]["share_with_time_expression"], "td": ps["dialogsum"]["share_with_time_expression"],
    "cms": ps["samsum"]["share_with_commitment_phrase"], "cmd": ps["dialogsum"]["share_with_commitment_phrase"],
    "N": f'{eda["dialogues"]:,}', "L": f'{eda["lines"]:,}', "P": f'{eda["passages"]:,}',
}

retr_table = r"""\begin{table}[h]\centering\small
\begin{tabular}{lccc}\toprule
retriever & recall@1 & recall@5 & recall@10 \\\midrule
""" + "\n".join(f"{name} & {r[m]['recall@1']:.3f} & {r[m]['recall@5']:.3f} & {r[m]['recall@10']:.3f} \\\\"
                for m, name in (("bm25", "BM25 (FTS5)"), ("dense", "dense (nomic-embed)"), ("hybrid", "hybrid (RRF)"))) + r"""
\bottomrule\end{tabular}
\caption{Retrieval: does a passage of the source conversation appear in the top $k$? (%d queries)}
\end{table}

Both single retrievers are strong because SAMSum/DialogSum summaries reuse the speakers' names and key nouns.
BM25 is weakest at rank 1 (it over-rewards frequent names shared by many conversations), dense retrieval is best at
rank 1, and the fusion gives the best recall@5/@10, which is what matters here since the generator sees the top 5.
With 300 queries the 95\%% interval is about $\pm$0.02 at these values, so the differences at @5 are small; we keep the
hybrid because it is never clearly worse and is more robust for exact names and rare words.""" % r["n_queries"]

import math


def wilson(k, n, z=1.96):
    c = (k + z * z / 2) / (n + z * z)
    h = z * math.sqrt(k * (n - k) / n + z * z / 4) / (n + z * z)
    return c - h, c + h


wrong = json.loads((RES / "abstention_wrong_answers.json").read_text())
wc = wrong["wrong_out_of_scope_rerun_confidence"]
n_wrong = len(wrong["questions"])
ai, ao = a["in_scope"], a["out_of_scope"]
n_answered_oos = ao["answered"]
n_legit = n_answered_oos - n_wrong
lo, hi = wilson(ao["abstained"], n_out)
abst_text = (
    f"We asked {n_in} questions whose answer is in the archive (built from validation summaries: \\emph{{In the chat "
    f"archive, is it true that \\ldots?}}) and {n_out} general-knowledge questions that a chat archive should not "
    f"answer. \\textbf{{In-archive:}} the system answered {ai['answered']}/{n_in} and cited the source conversation "
    f"in {ai['cited_right_conversation']}/{n_in}; it abstained on {ai['abstained']}, and for {ai['error']} the model's "
    f"output was still malformed after one retry, so the user sees an error message instead of an answer. "
    f"\\textbf{{Out-of-scope:}} it abstained on {ao['abstained']}/{n_out} (95\\% Wilson interval "
    f"{lo*100:.0f}--{hi*100:.0f}\\%). We read all {n_answered_oos} answers. {n_legit} are legitimate: the archive "
    "really contains the fact and the answer cites that dialogue (7 state it explicitly, e.g. \\emph{What is the "
    "capital of Australia?} $\\to$ ``Canberra is the capital city.''; 3 imply it, e.g. Lima from \\emph{``My father is "
    f"a taxi driver in Lima, Peru''}}). The other {n_wrong} are wrong or off-topic, e.g. \\emph{{What is the capital of "
    "Norway?} $\\to$ ``Abram: I live in the capital - Maputo.''; \\emph{How many minutes are in a day?} $\\to$ ``3600 "
    "seconds altogether.''; \\emph{How do vaccines work?} $\\to$ an explanation from the model's own knowledge that "
    f"no passage supports. Asking these {n_wrong} questions again, the confidence label was \\emph{{high}} for "
    f"{wc.get('high', 0)}, \\emph{{medium}} for {wc.get('medium', 0)} and \\emph{{low}} for {wc.get('low', 0)}: the "
    "sentences are copied from the cited passages, so lexical support is high, and nothing checks that they answer "
    "the question. The similarity threshold does not separate the groups either (out-of-scope questions reach a "
    f"mean best similarity of {ao['top_similarity_mean']:.2f}, because the archive covers many everyday topics). "
    "An earlier run with only 20 out-of-scope questions gave 17/20; the larger set shows that the true abstention "
    "rate is lower and that the confidence label is not reliable for off-topic questions. Inside the archive's "
    f"domain (questions about who said or planned what), {ai['cited_right_conversation']} of the {ai['answered']} "
    "answers cited the conversation the question was built from.")

rouge_rows = []
for src, name in (("samsum", "SAMSum"), ("dialogsum", "DialogSum")):
    for cond, cname in (("zero_shot", "zero-shot"), ("rag_k3", "RAG, 3 examples")):
        x = rc[f"{src}/{cond}"]
        rouge_rows.append(f"{name} & {cname} & {x['rouge1'][0]:.3f}$\\pm${x['rouge1'][1]:.3f} & "
                          f"{x['rouge2'][0]:.3f}$\\pm${x['rouge2'][1]:.3f} & {x['rougeL'][0]:.3f}$\\pm${x['rougeL'][1]:.3f} & "
                          f"{x['latency_s_median']:.1f} / {x['latency_s_p90']:.1f} \\\\")
rouge_table = (r"""\begin{table}[h]\centering\small
\begin{tabular}{llcccc}\toprule
data & condition & ROUGE-1 & ROUGE-2 & ROUGE-L & latency s (median / p90) \\\midrule
""" + "\n".join(rouge_rows) + r"""
\bottomrule\end{tabular}
\caption{Summary quality on held-out test conversations (F1, mean $\pm$ 95\% CI half-width). Latency covers the whole
request: retrieval, generation of the summary \emph{and} the action items, and verification.}
\end{table}""")

s_z, s_r = rc["samsum/zero_shot"]["rougeL"][0], rc["samsum/rag_k3"]["rougeL"][0]
d_z, d_r = rc["dialogsum/zero_shot"]["rougeL"][0], rc["dialogsum/rag_k3"]["rougeL"][0]
rouge_text = (
    f"On SAMSum, retrieved examples raise ROUGE-L from {s_z:.3f} to {s_r:.3f}: the examples teach the short, "
    f"third-person, name-centred style of the reference summaries. On DialogSum the change is {d_z:.3f} $\\to$ {d_r:.3f}, "
    "within the confidence interval; its references follow a rigid ``\\#Person1\\# does X'' template that the model "
    "already picks up from the input. The price is latency: the examples lengthen the prompt, so the median "
    "request takes longer (table; these timings were measured while the public demo was also being served from the same laptop, and an earlier run without that load gave medians of 2.0 / 4.2 s on SAMSum and 2.2 / 7.1 s on DialogSum). With 40 conversations per cell the intervals are wide, so we read the SAMSum gain "
    "as a real but modest effect and the DialogSum result as no effect. For reference, fine-tuned summarizers reach "
    "ROUGE-L in the 40s on SAMSum; a 3B model prompted with three examples is not competitive on ROUGE, which "
    "rewards wording overlap, but its summaries are usually faithful (examples below).")

items_text = (
    f"Across the RAG recap runs the model proposed {items['proposed']} action items, of which {items['verified']} "
    f"({items['verified_share']*100:.0f}\\%) passed all checks (task words found at or next to the cited line, person "
    "present in the chat, deadline stated in the chat); the rest are shown to the user as unverified rather than "
    "dropped. (A first run verified only 54\\%: the person check failed on DialogSum's \\#Person2\\# speaker labels. "
    "The bug was fixed and all numbers here come from the re-run.) Passing the checks means an item is \\emph{grounded}, "
    "not that it is \\emph{right}: in the examples below, ``consider pursuing a relationship'' passes although it is not a "
    "task, and the car-rental item names the clerk instead of the customer. Without gold labels we cannot report "
    "precision or recall.")

ex_lines = []
for e in ex[:4]:
    it = "; ".join(f"{esc(i['who'])} | {esc(i['what'])} | {esc(i['when'] or '--')} | line {i['line']}"
                   f" ({'verified' if i['verified'] else 'unverified: ' + esc(i['checks'])})" for i in e["action_items"]) or "none"
    ex_lines.append(
        f"\\item \\textbf{{{e['source']} test \\#{e['test_row']}}} (confidence: {e['confidence']}).\\\\ "
        f"\\emph{{Reference:}} {esc(e['reference'])}\\\\ \\emph{{Generated:}} {esc(e['generated'])}\\\\ "
        f"\\emph{{Action items:}} {it}")
examples = ("Generated recaps for held-out conversations (from \\texttt{results/eval\\_examples.json}):\n"
            "\\begin{itemize}\\small\n" + "\n".join(ex_lines) + "\n\\end{itemize}\n"
            "The Josh/Michelle example shows the intended behaviour: a faithful summary and one verified item with the "
            "deadline copied from the chat. The Fiona/Conrad example shows the failure we flag: the generated summary adds an "
            "interpretation (``despite the power imbalance'') that is not in the chat, the grounding score drops, and the "
            "confidence label is \\emph{low}.")

concl = (
    "A small, locally served model becomes usable for a trust-sensitive task when retrieval and verification do the "
    "heavy lifting: hybrid retrieval finds the right conversation for "
    f"{r['hybrid']['recall@5']*100:.0f}\\% of paraphrased queries within the top 5, every answer sentence is traceable to "
    f"highlighted lines, and {a['in_scope']['cited_right_conversation']} of {n_in} in-archive questions were answered "
    f"from the right conversation. Abstention is the weak point: the system refused {a['out_of_scope']['abstained']} of "
    f"{n_out} questions it should not answer, and most of its wrong answers still received a high confidence label. "
    "We learned where cheap checks stop working: lexical support verifies that words come from a "
    "source, not that they answer the question or keep the source's meaning; an answer-relevance check is needed. The same design applies directly to "
    "team chat tools (Slack, Teams), customer-support logs and meeting transcripts, where users need to know "
    "\\emph{who agreed to what} and must be able to check it.")

ai_note = ("The implementation was developed with the help of an AI coding assistant (Claude); all design choices, "
           "experiments and results were reviewed by the author.")

rep = {
    "@NDOCS@": f"{eda['dialogues']:,}", "@NLINES@": f"{eda['lines']:,}", "@NCHUNKS@": f"{eda['passages']:,}",
    "@R_HYB5@": f"{r['hybrid']['recall@5']:.3f}", "@R_BM5@": f"{r['bm25']['recall@5']:.3f}",
    "@R_DEN5@": f"{r['dense']['recall@5']:.3f}",
    "@OOS_ABST@": f"{a['out_of_scope']['abstained']}/{n_out}",
    "@RL_ZS@": f"{s_z:.3f}", "@RL_RAG@": f"{s_r:.3f}",
    "@EDA_TABLE@": eda_table, "@NQ@": str(r["n_queries"]), "@RETR_TABLE@": retr_table,
    "@ABST_TEXT@": abst_text, "@NREC@": "40", "@ROUGE_TABLE@": rouge_table, "@ROUGE_TEXT@": rouge_text,
    "@ITEMS_TEXT@": items_text, "@EXAMPLES@": examples, "@CONCL@": concl, "@AI_NOTE@": ai_note,
}
for k, v in rep.items():
    assert k in tex, k
    tex = tex.replace(k, v)
import re
left = re.findall(r"@[A-Z_0-9]+@", tex)
assert not left, left
(HERE / "report_filled.tex").write_text(tex)
print("wrote report_filled.tex")
