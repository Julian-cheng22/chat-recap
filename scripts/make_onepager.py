"""One-slide summary for the class master deck (slides/chat_recap_onepager.pptx).

Usage:  python scripts/make_onepager.py [--endpoint http://136.65.116.128] [--ldap cheng.qin]
"""
import argparse
import json
import sys
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches, Pt

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from chatrecap import config  # noqa: E402

RES = config.ROOT / "results"
DARK, ACCENT, GREY = RGBColor(0x22, 0x2B, 0x3A), RGBColor(0x1F, 0x6F, 0xB2), RGBColor(0x5A, 0x63, 0x70)
BAR, BOX = RGBColor(0x3C, 0x3C, 0x3C), RGBColor(0xE3, 0xEF, 0xDB)
REPO = "https://github.com/Julian-cheng22/chat-recap"
SAMSUM = "https://huggingface.co/datasets/knkarthick/samsum"
DIALOGSUM = "https://huggingface.co/datasets/knkarthick/dialogsum"


def textbox(slide, left, top, width, height):
    tf = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height)).text_frame
    tf.word_wrap = True
    return tf


def para(tf, parts, size=13, color=DARK, space=3, first=False, bullet=False):
    """parts: list of (text, style) where style is a set of 'b', 'i', 'a' (accent) or a URL for a link."""
    p = tf.paragraphs[0] if first else tf.add_paragraph()
    p.space_after = Pt(space)
    p.alignment = PP_ALIGN.LEFT
    if bullet:
        parts = [("• ", set())] + parts
    for text, style in parts:
        r = p.add_run()
        r.text = text
        r.font.size, r.font.color.rgb = Pt(size), color
        if isinstance(style, str):
            r.hyperlink.address = style
            r.font.color.rgb = ACCENT
            r.font.underline = True
        else:
            r.font.bold = "b" in style
            r.font.italic = "i" in style
            if "a" in style:
                r.font.color.rgb = ACCENT
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--endpoint", default="http://136.65.116.128")
    ap.add_argument("--ldap", default="cheng.qin")
    args = ap.parse_args()
    ev = json.loads((RES / "eval.json").read_text())
    eda = json.loads((RES / "eda_stats.json").read_text())
    r, a, rc = ev["retrieval"], ev["abstention"], ev["recap"]
    items = rc["action_items"]

    prs = Presentation()
    prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
    s = prs.slides.add_slide(prs.slide_layouts[6])

    # Title bar
    bar = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, prs.slide_width, Inches(0.95))
    bar.fill.solid()
    bar.fill.fore_color.rgb = BAR
    bar.line.fill.background()
    tf = bar.text_frame
    tf.margin_left = Inches(0.45)
    para(tf, [("Chat Recap: chat summaries and answers you can check", {"b"})], size=26,
         color=RGBColor(0xFF, 0xFF, 0xFF), first=True)
    tf = textbox(s, 0.45, 1.0, 8.0, 0.4)
    who = "Qingyu Cheng" + (f" (@{args.ldap})" if args.ldap else "")
    para(tf, [(who, {"b"}), ("  ·  CS 6120 Fall 2026  ·  solo project", set())], size=13, color=GREY, first=True)

    # Left column
    tf = textbox(s, 0.45, 1.45, 7.9, 5.4)
    para(tf, [("Background", {"b", "a"})], size=15, first=True)
    para(tf, [("Group chats bury decisions and tasks, and LLM recaps invent names, tasks and deadlines. "
               "Chat Recap answers questions over a chat archive and recaps a pasted chat; ", set()),
              ("every sentence cites the exact chat lines", {"b"}),
              (", and it says “I could not find this” when the archive has no answer.", set())], size=13, space=8)

    para(tf, [("Data", {"b", "a"})], size=15)
    para(tf, [("SAMSum", SAMSUM), (" + ", set()), ("DialogSum", DIALOGSUM),
              (f": {eda['dialogues']:,} conversations, {eda['lines']:,} messages → "
               f"{eda['passages']:,} passages (8 turns, 2-turn overlap so citations point to exact lines)", set())],
         size=13, bullet=True)
    para(tf, [("Hard part: short, informal chats where many conversations share the same first names, "
               "and no gold labels for action items", set())], size=13, bullet=True, space=8)

    para(tf, [("How it works", {"b", "a"})], size=15)
    para(tf, [("Hybrid retrieval: BM25 + nomic-embed vectors, fused with RRF", set())], size=13, bullet=True)
    para(tf, [("Llama 3.2 3B on Ollama (local, JSON output) → code checks every sentence and action item "
               "(cited line, person, deadline) and sets a confidence label", set())], size=13, bullet=True, space=8)

    para(tf, [("Results", {"b", "a"})], size=15)
    para(tf, [(f"Retrieval recall@5 = {r['hybrid']['recall@5']:.3f}", {"b"}), (f" ({r['n_queries']} queries)", set())],
         size=13, bullet=True)
    n_in = a["in_scope"]["answered"] + a["in_scope"]["abstained"]
    n_out = a["out_of_scope"]["answered"] + a["out_of_scope"]["abstained"]
    para(tf, [(f"In-archive questions: {a['in_scope']['cited_right_conversation']}/{n_in} answered with the right "
               f"conversation cited; out-of-archive: {a['out_of_scope']['abstained']}/{n_out} refused", set())],
         size=13, bullet=True)
    z, g = rc["samsum/zero_shot"]["rougeL"][0], rc["samsum/rag_k3"]["rougeL"][0]
    para(tf, [(f"Action items: {items['verified']}/{items['proposed']} pass verification; "
               f"SAMSum ROUGE-L {z:.3f} → {g:.3f} with retrieved examples", set())], size=13, bullet=True)

    # Right box: example queries
    box = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(8.65), Inches(1.45), Inches(4.25), Inches(4.0))
    box.fill.solid()
    box.fill.fore_color.rgb = BOX
    box.line.fill.background()
    box.shadow.inherit = False
    tf = box.text_frame
    tf.word_wrap = True
    for m in ("margin_left", "margin_right", "margin_top"):
        setattr(tf, m, Inches(0.18))
    tf.vertical_anchor = 1  # top
    para(tf, [("TRY ASKING", {"b"})], size=14, first=True, space=6)
    for q, ans in [("When will Sadie borrow Chloe's bike?", "Wednesday evening · samsum/validation #24"),
                   ("What will Clara prepare for Phil?", "a report on absenteeism and lateness · #31"),
                   ("Where did Cathy leave her sunglasses?", "at Broke's house · #47")]:
        para(tf, [(f"“{q}”", {"b"})], size=12, space=0)
        para(tf, [(ans, set())], size=11, color=GREY, space=6)
    para(tf, [("Not in the archive → refuses:", {"b"})], size=12, space=0)
    para(tf, [("“What is the best burrito in Boston?”", {"i"})], size=11, color=GREY, space=8)
    para(tf, [("RECAP A CHAT", {"b"})], size=14, space=4)
    para(tf, [("Paste a chat (Name: message) → summary + who / what / when action items, each checked "
               "against the line it came from", set())], size=11, color=GREY)

    # Links
    tf = textbox(s, 8.65, 5.6, 4.3, 0.8)
    para(tf, [("Demo: ", {"b"}), (args.endpoint, args.endpoint)], size=13, first=True, space=2)
    para(tf, [("Code: ", {"b"}), ("github.com/Julian-cheng22/chat-recap", REPO)], size=13)

    out = config.ROOT / "slides"
    out.mkdir(exist_ok=True)
    prs.save(out / "chat_recap_onepager.pptx")
    print("wrote", out / "chat_recap_onepager.pptx")


if __name__ == "__main__":
    main()
