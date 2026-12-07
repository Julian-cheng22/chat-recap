"""Build the 3-minute pitch deck (slides/chat_recap.pptx) from results/eval.json.

Usage:  python scripts/make_slides.py --endpoint https://....trycloudflare.com
"""
import argparse
import json
import sys
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.util import Inches, Pt

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from chatrecap import config  # noqa: E402

RES = config.ROOT / "results"
DARK, ACCENT, GREY = RGBColor(0x1F, 0x2A, 0x44), RGBColor(0x2E, 0x6F, 0xD8), RGBColor(0x55, 0x5F, 0x6D)


def add_slide(prs, title):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    tb = s.shapes.add_textbox(Inches(0.5), Inches(0.3), Inches(12.3), Inches(0.9)).text_frame
    tb.text = title
    p = tb.paragraphs[0]
    p.font.size, p.font.bold, p.font.color.rgb = Pt(32), True, DARK
    return s


def bullets(slide, items, left=0.6, top=1.3, width=12.0, height=5.5, size=20):
    tf = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height)).text_frame
    tf.word_wrap = True
    for i, item in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        sub = item.startswith("  ")
        p.text = ("– " if sub else "• ") + item.strip()
        p.level = 1 if sub else 0
        p.font.size = Pt(size - 3 if sub else size)
        p.font.color.rgb = GREY if sub else DARK
        p.space_after = Pt(6)
    return tf


def table(slide, rows, left, top, width, col_w=None, size=14):
    shape = slide.shapes.add_table(len(rows), len(rows[0]), Inches(left), Inches(top), Inches(width),
                                   Inches(0.4 * len(rows)))
    t = shape.table
    for r, row in enumerate(rows):
        for c, val in enumerate(row):
            cell = t.cell(r, c)
            cell.text = str(val)
            for p in cell.text_frame.paragraphs:
                p.font.size = Pt(size)
                p.font.bold = r == 0
    if col_w:
        for c, w in enumerate(col_w):
            t.columns[c].width = Inches(w)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--endpoint", required=True)
    args = ap.parse_args()
    ev = json.loads((RES / "eval.json").read_text())
    eda = json.loads((RES / "eda_stats.json").read_text())
    repo = "github.com/Julian-cheng22/chat-recap"

    prs = Presentation()
    prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)

    # 1. Title
    s = add_slide(prs, "Chat Recap")
    bullets(s, ["RAG over a chat archive: summaries, action items and answers you can verify",
                f"{eda['dialogues']:,} conversations · {eda['lines']:,} messages · {eda['passages']:,} passages "
                "(SAMSum + DialogSum)",
                "Local LLMs only: Llama 3.2 3B + nomic-embed-text on Ollama · Streamlit · Docker",
                f"Live demo: {args.endpoint}",
                f"Code: {repo}",
                "Qingyu Cheng · CS 6120 Fall 2026"], top=1.5, size=22)

    # 2. Problem (Heilmeier)
    s = add_slide(prs, "What problem, and why now?")
    bullets(s, ["Group chats bury decisions and tasks; people who missed them scroll back",
                "LLM summaries help, but invent names, tasks and deadlines",
                "  a recap that assigns the wrong task to the wrong person is worse than none",
                "Goal: every statement the system makes can be traced to a line of text",
                "Two capabilities",
                "  Ask the archive: answers cite passages sentence by sentence (click → highlighted lines + dataset row)",
                "  Recap a chat: summary + who / what / when action items, each tied to the chat line"])

    # 3. Architecture
    s = add_slide(prs, "System")
    s.shapes.add_picture(str(RES / "diagram.png"), Inches(0.8), Inches(1.3), width=Inches(8.2))
    bullets(s, ["Hybrid retrieval: BM25 (SQLite FTS5) + dense vectors, fused with RRF",
                "8-turn passages with 2-turn overlap → citations point to exact lines",
                "Docker entry script pulls models, downloads data, builds the index",
                "Public demo: Docker app + Ollama on a Google Cloud VM (8 vCPU, no GPU)"],
            left=9.2, top=1.4, width=3.9, size=15)

    # 4. Hallucination control
    s = add_slide(prs, "Knowing when it doesn't know")
    bullets(s, ["Abstain: best passage similarity < 0.60 → “I could not find this in the chat archive.”",
                "Model can also mark a question unanswerable (JSON output, one retry if malformed)",
                "Per-sentence support: share of content words found in the cited passages",
                "Action items: line, person and deadline must appear in the chat; failures shown separately",
                "Summary: names that never occur in the chat are flagged",
                "Confidence label (high / medium / low / none) computed by code, not self-reported",
                "Corner cases: empty / huge input, no speakers, WhatsApp timestamps, LLM down, prompt injection"])

    # 5. Results
    s = add_slide(prs, "Results")
    r = ev["retrieval"]
    table(s, [["Retrieval (summary → its chat)", "R@1", "R@5", "R@10"]] +
          [[m, r[m]["recall@1"], r[m]["recall@5"], r[m]["recall@10"]] for m in ("bm25", "dense", "hybrid")],
          0.6, 1.4, 6.0, size=14)
    rc = ev["recap"]
    rows = [["Summary (ROUGE-L F1)", "zero-shot", "RAG k=3", "median s"]]
    for src in config.DATASETS:
        z, g = rc[f"{src}/zero_shot"], rc[f"{src}/rag_k3"]
        rows.append([src, f"{z['rougeL'][0]:.3f}", f"{g['rougeL'][0]:.3f}", g["latency_s_median"]])
    table(s, rows, 6.9, 1.4, 6.0, size=14)
    a = ev["abstention"]
    n_in = sum(v for k, v in a["in_scope"].items() if k in ("answered", "abstained", "error"))
    n_out = sum(v for k, v in a["out_of_scope"].items() if k in ("answered", "abstained", "error"))
    items = rc["action_items"]
    bullets(s, [f"Out-of-scope questions: abstained on {a['out_of_scope']['abstained']}/{n_out}",
                f"In-archive questions: answered {a['in_scope']['answered']}/{n_in}, "
                f"cited the right conversation in {a['in_scope']['cited_right_conversation']}/{n_in}",
                f"Action items passing all checks: {items['verified']}/{items['proposed']}",
                "Full numbers, CIs and examples in the writeup"], top=4.2, size=18)

    # 6. Takeaways
    s = add_slide(prs, "Takeaways & next steps")
    bullets(s, ["Hybrid retrieval beats either retriever alone on chats (names + paraphrases)",
                "A 3B local model is fast enough; verification code, not model size, gives trust",
                "Next: NLI-based support check, gold action-item labels, per-user archives (Slack)",
                f"Try it: {args.endpoint}"])

    out = config.ROOT / "slides"
    out.mkdir(exist_ok=True)
    prs.save(out / "chat_recap.pptx")
    print("wrote", out / "chat_recap.pptx")


if __name__ == "__main__":
    main()
