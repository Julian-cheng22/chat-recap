"""One-slide summary for the class master deck (slides/chat_recap_onepager.pptx).

Usage:  python scripts/make_onepager.py [--endpoint http://136.65.116.128] [--ldap cheng.qin]
"""
import argparse
import json
import sys
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from chatrecap import config  # noqa: E402

RES = config.ROOT / "results"
NAVY = RGBColor(0x1B, 0x26, 0x3B)
TEAL = RGBColor(0x0E, 0x9F, 0x8E)
TEAL_LIGHT = RGBColor(0xD8, 0xF2, 0xEE)
ORANGE = RGBColor(0xF2, 0x8C, 0x28)
ORANGE_LIGHT = RGBColor(0xFD, 0xEB, 0xD7)
RED_LIGHT = RGBColor(0xFB, 0xE0, 0xDD)
RED = RGBColor(0xC0, 0x39, 0x2B)
GREY = RGBColor(0x5F, 0x68, 0x75)
PANEL = RGBColor(0xF3, 0xF5, 0xF8)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
REPO = "https://github.com/Julian-cheng22/chat-recap"
SAMSUM = "https://huggingface.co/datasets/knkarthick/samsum"
DIALOGSUM = "https://huggingface.co/datasets/knkarthick/dialogsum"
ICONS = config.ROOT / "slides" / "icons"


def shape(slide, kind, left, top, width, height, fill, line=None, radius=None):
    s = slide.shapes.add_shape(kind, Inches(left), Inches(top), Inches(width), Inches(height))
    s.shadow.inherit = False
    if fill is None:
        s.fill.background()
    else:
        s.fill.solid()
        s.fill.fore_color.rgb = fill
    if line is None:
        s.line.fill.background()
    else:
        s.line.color.rgb = line
        s.line.width = Pt(1.25)
    if radius is not None and kind == MSO_SHAPE.ROUNDED_RECTANGLE:
        s.adjustments[0] = radius
    tf = s.text_frame
    tf.word_wrap = True
    for m in ("margin_left", "margin_right", "margin_top", "margin_bottom"):
        setattr(tf, m, Inches(0.08))
    return s


def runs(tf, parts, size=12, color=NAVY, align=PP_ALIGN.LEFT, first=False, space=2):
    """parts: list of (text, style); style is a set of b / i / teal / orange / grey / white / red, or a URL."""
    p = tf.paragraphs[0] if first else tf.add_paragraph()
    p.alignment, p.space_after = align, Pt(space)
    for text, style in parts:
        r = p.add_run()
        r.text = text
        r.font.size, r.font.color.rgb, r.font.name = Pt(size), color, "Calibri"
        if isinstance(style, str):
            r.hyperlink.address = style
            r.font.color.rgb, r.font.underline = TEAL, True
            continue
        r.font.bold, r.font.italic = "b" in style, "i" in style
        for key, col in (("teal", TEAL), ("orange", ORANGE), ("grey", GREY), ("white", WHITE), ("red", RED)):
            if key in style:
                r.font.color.rgb = col
    return p


def textbox(slide, left, top, width, height):
    tf = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height)).text_frame
    tf.word_wrap = True
    for m in ("margin_left", "margin_right", "margin_top", "margin_bottom"):
        setattr(tf, m, Inches(0.02))
    return tf


def arrow(slide, x1, y, x2):
    c = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y), Inches(x2), Inches(y))
    c.line.color.rgb, c.line.width = GREY, Pt(2)
    ln = c.line._get_or_add_ln()
    ln.append(ln.makeelement("{http://schemas.openxmlformats.org/drawingml/2006/main}tailEnd", {"type": "triangle"}))


def icon(slide, name, left, top, size):
    slide.shapes.add_picture(str(ICONS / f"{name}.png"), Inches(left), Inches(top), height=Inches(size))


def bubble(slide, top, user=True, height=0.45, fill=None):
    left, width = (9.55, 3.2) if user else (8.6, 3.75)
    b = shape(slide, MSO_SHAPE.ROUNDED_RECTANGLE, left, top, width, height,
              fill or (NAVY if user else WHITE), radius=0.3)
    b.text_frame.vertical_anchor = MSO_ANCHOR.MIDDLE
    b.text_frame.margin_left = b.text_frame.margin_right = Inches(0.14)
    return b.text_frame


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--endpoint", default="http://136.65.116.128")
    ap.add_argument("--ldap", default="cheng.qin")
    args = ap.parse_args()
    ev = json.loads((RES / "eval.json").read_text())
    eda = json.loads((RES / "eda_stats.json").read_text())
    r, a, rc = ev["retrieval"], ev["abstention"], ev["recap"]
    items = rc["action_items"]
    n_in = a["in_scope"]["answered"] + a["in_scope"]["abstained"]
    n_out = a["out_of_scope"]["answered"] + a["out_of_scope"]["abstained"]

    prs = Presentation()
    prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
    s = prs.slides.add_slide(prs.slide_layouts[6])

    # Header band
    shape(s, MSO_SHAPE.RECTANGLE, 0, 0, 13.333, 1.15, NAVY)
    shape(s, MSO_SHAPE.RECTANGLE, 0, 1.15, 13.333, 0.07, TEAL)
    icon(s, "chat", 0.42, 0.2, 0.75)
    tf = textbox(s, 1.32, 0.14, 8.8, 0.6)
    runs(tf, [("Chat Recap", {"b", "white"}), ("   RAG over group chats that shows its sources", {"white"})],
         size=26, first=True)
    tf = textbox(s, 1.34, 0.72, 8.8, 0.35)
    who = "Qingyu Cheng" + (f" (@{args.ldap})" if args.ldap else "")
    runs(tf, [(who, {"b", "white"}), ("  ·  CS 6120 Fall 2026", {"white"})], size=13, first=True)
    badge = shape(s, MSO_SHAPE.ROUNDED_RECTANGLE, 10.2, 0.3, 2.75, 0.55, TEAL, radius=0.5)
    badge.text_frame.vertical_anchor = MSO_ANCHOR.MIDDLE
    runs(badge.text_frame, [("Every sentence → a chat line", {"b", "white"})], size=12,
         align=PP_ALIGN.CENTER, first=True)

    # Problem / data / hard part, one row each with an icon
    rows = [(1.42, "warning", [("Problem  ", {"b", "teal"}),
             ("Group chats bury who agreed to do what. LLM recaps help, but they invent names, tasks and "
              "deadlines, and you can't tell which parts are true.", set())]),
            (2.03, "books", [("Data  ", {"b", "teal"}), ("SAMSum", SAMSUM), (" + ", set()), ("DialogSum", DIALOGSUM),
             (f": {eda['dialogues']:,} chats · {eda['lines']:,} messages · {eda['passages']:,} passages", set())]),
            (2.4, "puzzle", [("Hard part  ", {"b", "orange"}),
             ("short, slangy chats where many conversations share the same first names, "
              "and no gold labels for action items", set())])]
    for top, ic, parts in rows:
        icon(s, ic, 0.45, top + 0.01, 0.27)
        runs(textbox(s, 0.85, top, 7.2, 0.55), parts, size=13, first=True)

    # Pipeline
    y, h, w, gap = 3.03, 1.2, 1.62, 0.37
    x = 0.45
    steps = [("28.5k chats", "8-turn passages,\nexact line numbers", PANEL, "books"),
             ("Hybrid search", "BM25 + embeddings,\nfused with RRF", PANEL, "search"),
             ("Llama 3.2 3B", "local (Ollama),\nJSON + citations", PANEL, "brain"),
             ("Verify in code", "support · person ·\ndeadline · confidence", TEAL_LIGHT, "check")]
    for i, (head, sub, fill, ic) in enumerate(steps):
        box = shape(s, MSO_SHAPE.ROUNDED_RECTANGLE, x, y, w, h, fill, line=TEAL if i == 3 else None, radius=0.15)
        box.text_frame.vertical_anchor = MSO_ANCHOR.BOTTOM
        box.text_frame.margin_bottom = Inches(0.1)
        icon(s, ic, x + w / 2 - 0.18, y + 0.09, 0.36)
        runs(box.text_frame, [(head, {"b"})], size=13, align=PP_ALIGN.CENTER, first=True, space=1)
        runs(box.text_frame, [(sub, {"grey"})], size=10, align=PP_ALIGN.CENTER)
        if i < 3:
            arrow(s, x + w + 0.04, y + h / 2, x + w + gap - 0.04)
        x += w + gap

    # Stat tiles
    stats = [(f"{r['hybrid']['recall@5']:.3f}", "retrieval recall@5", TEAL),
             (f"{a['in_scope']['cited_right_conversation']}/{n_in}", "in-archive answers\ncite the right chat", TEAL),
             (f"{a['out_of_scope']['abstained']}/{n_out}", "out-of-archive\nquestions refused", ORANGE),
             (f"{items['verified']}/{items['proposed']}", "action items pass\nverification", TEAL)]
    x = 0.45
    for big, label, col in stats:
        tile = shape(s, MSO_SHAPE.ROUNDED_RECTANGLE, x, 4.38, w, 1.28, WHITE, line=col, radius=0.12)
        tile.text_frame.vertical_anchor = MSO_ANCHOR.MIDDLE
        runs(tile.text_frame, [(big, {"b"})], size=30, color=col, align=PP_ALIGN.CENTER, first=True, space=0)
        runs(tile.text_frame, [(label, {"grey"})], size=10, align=PP_ALIGN.CENTER)
        x += w + gap
    z, g = rc["samsum/zero_shot"]["rougeL"][0], rc["samsum/rag_k3"]["rougeL"][0]
    icon(s, "sparkles", 0.45, 5.79, 0.25)
    tf = textbox(s, 0.8, 5.78, 7.3, 0.35)
    runs(tf, [("Summaries: ", {"b"}), (f"retrieved examples lift SAMSum ROUGE-L {z:.3f} → {g:.3f}  ·  "
                                      "95% CIs in the writeup", {"grey"})], size=11, first=True)

    # Demo card: what the live demo returns
    shape(s, MSO_SHAPE.ROUNDED_RECTANGLE, 8.45, 1.42, 4.45, 4.8, PANEL, radius=0.05)
    icon(s, "rocket", 8.65, 1.53, 0.3)
    tf = textbox(s, 9.05, 1.52, 3.7, 0.35)
    runs(tf, [("TRY IT LIVE", {"b", "teal"}), ("   answers from the demo", {"grey"})], size=12, first=True)

    t = bubble(s, 1.95)
    runs(t, [("When will Sadie borrow Chloe's bike?", {"white"})], size=12, first=True)
    t = bubble(s, 2.48, user=False, height=0.8)
    runs(t, [("Sadie will borrow Chloe's bike on ", set()), ("Wednesday evening", {"b"}), (".", set())],
         size=12, first=True, space=3)
    runs(t, [("[1] samsum/validation #24, lines 1–6", {"teal"}), ("   ● high", {"b", "teal"})], size=10)

    t = bubble(s, 3.45)
    runs(t, [("Where did Cathy leave her sunglasses?", {"white"})], size=12, first=True)
    t = bubble(s, 3.98, user=False, height=0.62)
    runs(t, [("Cathy left her sunglasses at ", set()), ("Broke's house", {"b"}), (".", set())],
         size=12, first=True, space=2)
    runs(t, [("[1] samsum/validation #47, lines 1–4", {"teal"}), ("   ● high", {"b", "teal"})], size=10)

    t = bubble(s, 4.78)
    runs(t, [("What's the best burrito in Boston?", {"white"})], size=12, first=True)
    t = bubble(s, 5.31, user=False, height=0.55, fill=RED_LIGHT)
    icon(s, "no", 12.45, 5.43, 0.3)
    runs(t, [("I could not find this in the chat archive.", {"i"}), ("  ● none", {"b", "red"})],
         size=12, first=True)

    # Recap strip + links
    strip = shape(s, MSO_SHAPE.ROUNDED_RECTANGLE, 0.45, 6.3, 7.6, 0.8, ORANGE_LIGHT, radius=0.2)
    strip.text_frame.vertical_anchor = MSO_ANCHOR.MIDDLE
    strip.text_frame.margin_left = Inches(0.75)
    icon(s, "memo", 0.62, 6.48, 0.44)
    runs(strip.text_frame, [("Recap a chat: ", {"b", "orange"}),
                            ("paste any “Name: message” chat → summary + who / what / when action items, "
                             "each checked against the line it came from", set())], size=12, first=True)
    tf = textbox(s, 8.5, 6.35, 4.4, 0.8)
    runs(tf, [("Demo  ", {"b"}), (args.endpoint, args.endpoint)], size=14, first=True, space=4)
    runs(tf, [("Code  ", {"b"}), ("github.com/Julian-cheng22/chat-recap", REPO)], size=14)

    out = config.ROOT / "slides"
    out.mkdir(exist_ok=True)
    prs.save(out / "chat_recap_onepager.pptx")
    print("wrote", out / "chat_recap_onepager.pptx")


if __name__ == "__main__":
    main()
