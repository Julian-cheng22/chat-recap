"""Evaluation. Writes results/eval.json and results/eval_examples.json.

1. Retrieval: each held-in validation conversation's reference summary is used as a query;
   a hit means a passage of that conversation is in the top k.  Compares BM25, dense and hybrid.
2. Recap quality: ROUGE-1/2/L of generated summaries on held-out SAMSum and DialogSum test conversations,
   with retrieved examples (RAG, k=3) vs. without (zero-shot), plus latency.
3. Action-item grounding: share of proposed action items that pass the line/person/deadline checks.
4. Abstention: in-archive questions vs. out-of-scope questions -> how often the system answers or abstains.

Usage:  python scripts/evaluate.py [--n-retrieval 300] [--n-recap 40]
"""
import argparse
import json
import random
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from chatrecap import config, pipeline  # noqa: E402
from chatrecap.store import Store  # noqa: E402

OUT = config.ROOT / "results"
OUT.mkdir(exist_ok=True)

OUT_OF_SCOPE = [
    "What is the capital of Australia?", "Who won the 2018 FIFA World Cup?",
    "How do I compute the derivative of x squared?", "What is the boiling point of mercury?",
    "Explain how a transformer attention head works.", "What is the GDP of Japan?",
    "Who wrote the novel War and Peace?", "What is the speed of light in a vacuum?",
    "How many moons does Jupiter have?", "What programming language is Linux written in?",
    "What year did the Berlin Wall fall?", "What is the chemical formula of table salt?",
    "Who painted the Mona Lisa?", "What is the tallest mountain in Africa?",
    "How does public key cryptography work?", "What is the population of Canada?",
    "Who discovered penicillin?", "What is the largest ocean on Earth?",
    "What does the mitochondria do?", "What is the square root of 144?",
]


def mean_ci(xs):
    """Mean and a 95% normal-approximation confidence half-width."""
    m = statistics.mean(xs)
    h = 1.96 * statistics.stdev(xs) / len(xs) ** 0.5 if len(xs) > 1 else 0.0
    return round(m, 4), round(h, 4)


def eval_retrieval(store, n):
    rows = store.con.execute("SELECT doc_id, summary FROM dialogues WHERE split='validation'").fetchall()
    random.Random(0).shuffle(rows)
    rows = rows[:n]
    out = {}
    for method in ("bm25", "dense", "hybrid"):
        hits = {1: 0, 5: 0, 10: 0}
        for doc_id, summary in rows:
            got = [p.doc_id for p in store.search(summary, k=10, method=method)]
            for k in hits:
                hits[k] += doc_id in got[:k]
        out[method] = {f"recall@{k}": round(v / len(rows), 3) for k, v in hits.items()}
        print("retrieval", method, out[method], flush=True)
    return {"n_queries": len(rows), **out}


def eval_recap(store, n):
    from datasets import load_dataset
    from rouge_score import rouge_scorer

    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
    results, examples, items_total, items_ok = {}, [], 0, 0
    for source, repo in config.DATASETS.items():
        test = load_dataset(repo, split="test")
        idx = random.Random(1).sample(range(len(test)), n)
        for cond, k in (("zero_shot", 0), ("rag_k3", 3)):
            scores = {"rouge1": [], "rouge2": [], "rougeL": []}
            lat = []
            for j, i in enumerate(idx):
                ex = test[i]
                try:
                    r = pipeline.recap(store, ex["dialogue"], length="short", k_examples=k)
                except Exception as e:  # count as an empty summary
                    print("error", source, i, e, flush=True)
                    r = {"summary": "", "items": [], "stats": {"latency_s": 0}}
                s = scorer.score(ex["summary"], r["summary"])
                for key in scores:
                    scores[key].append(s[key].fmeasure)
                lat.append(r["stats"].get("latency_s", 0))
                if cond == "rag_k3":
                    items_total += len(r["items"])
                    items_ok += sum(it["verified"] for it in r["items"])
                    if j < 3:
                        examples.append({"source": source, "test_row": i, "dialogue": ex["dialogue"],
                                         "reference": ex["summary"], "generated": r["summary"],
                                         "action_items": r["items"], "confidence": r.get("confidence")})
            results[f"{source}/{cond}"] = {
                **{k2: mean_ci(v) for k2, v in scores.items()},
                "latency_s_median": round(statistics.median(lat), 2),
                "latency_s_p90": round(sorted(lat)[int(0.9 * (len(lat) - 1))], 2),
            }
            print("recap", source, cond, results[f"{source}/{cond}"], flush=True)
    results["action_items"] = {"proposed": items_total, "verified": items_ok,
                               "verified_share": round(items_ok / items_total, 3) if items_total else None}
    return results, examples


def eval_abstention(store):
    rows = store.con.execute(
        "SELECT doc_id, summary FROM dialogues WHERE split='validation' AND source='samsum'").fetchall()
    random.Random(2).shuffle(rows)
    in_scope = []
    for doc_id, summary in rows[:len(OUT_OF_SCOPE)]:
        first = summary.split(". ")[0].rstrip(".")
        in_scope.append((doc_id, f"In the chat archive, is it true that {first}?"))
    out = {"in_scope": {"answered": 0, "abstained": 0, "cited_right_conversation": 0},
           "out_of_scope": {"answered": 0, "abstained": 0}, "examples": []}
    for doc_id, q in in_scope:
        r = pipeline.ask(store, q)
        key = "answered" if r["answerable"] else "abstained"
        out["in_scope"][key] += 1
        cited = {r["passages"][c - 1].doc_id for s in r["sentences"] for c in s["sources"]}
        out["in_scope"]["cited_right_conversation"] += doc_id in cited
        if len(out["examples"]) < 3:
            out["examples"].append({"q": q, "answer": r["answer"], "confidence": r["confidence"],
                                    "top_similarity": r["top_similarity"]})
    sims_out = []
    for q in OUT_OF_SCOPE:
        r = pipeline.ask(store, q)
        out["out_of_scope"]["answered" if r["answerable"] else "abstained"] += 1
        if r["answerable"]:
            out["out_of_scope"].setdefault("answered_questions", []).append({"q": q, "answer": r["answer"], "sources": [p.label for p in r["passages"]]})
        sims_out.append(r["top_similarity"])
        if len(out["examples"]) < 6:
            out["examples"].append({"q": q, "answer": r["answer"], "confidence": r["confidence"],
                                    "top_similarity": r["top_similarity"]})
    out["out_of_scope"]["top_similarity_mean"] = round(statistics.mean(sims_out), 3)
    print("abstention", {k: v for k, v in out.items() if k != "examples"}, flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-retrieval", type=int, default=300)
    ap.add_argument("--n-recap", type=int, default=40)
    args = ap.parse_args()
    store = Store()
    t0 = time.time()
    report = {"models": {"generator": config.GEN_MODEL, "embedder": config.EMB_MODEL},
              "retrieval": eval_retrieval(store, args.n_retrieval)}
    report["abstention"] = eval_abstention(store)
    report["recap"], examples = eval_recap(store, args.n_recap)
    report["runtime_min"] = round((time.time() - t0) / 60, 1)
    (OUT / "eval.json").write_text(json.dumps(report, indent=2))
    (OUT / "eval_examples.json").write_text(json.dumps(examples, indent=2))
    print("wrote", OUT / "eval.json")


if __name__ == "__main__":
    main()
