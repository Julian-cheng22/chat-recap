"""Exploratory data analysis of the indexed archive. Writes figures and stats to results/.

Usage:  python scripts/eda.py
"""
import json
import re
import sqlite3
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from chatrecap import config  # noqa: E402

OUT = config.ROOT / "results"
OUT.mkdir(exist_ok=True)
con = sqlite3.connect(config.DB_PATH)
df = pd.read_sql("SELECT source, split, dialogue, summary, n_lines FROM dialogues", con)
n_chunks = con.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]


def speakers(d):
    return len({l.split(":", 1)[0].strip() for l in d.split("\n") if ":" in l})


df["dialogue_words"] = df.dialogue.str.split().str.len()
df["summary_words"] = df.summary.str.split().str.len()
df["speakers"] = df.dialogue.map(speakers)
df["compression"] = df.summary_words / df.dialogue_words
df["has_time_word"] = df.dialogue.str.contains(
    r"\b(?:today|tonight|tomorrow|monday|tuesday|wednesday|thursday|friday|saturday|sunday|\d{1,2}(?::\d{2})?\s?(?:am|pm))\b",
    case=False, regex=True)
df["has_commitment"] = df.dialogue.str.contains(r"\b(?:I'll|I will|I can|can you|could you|please|let's)\b",
                                                case=False, regex=True)

stats = {"dialogues": int(len(df)), "passages": int(n_chunks), "lines": int(df.n_lines.sum()),
         "per_source": {}}
for src, g in df.groupby("source"):
    stats["per_source"][src] = {
        "dialogues": int(len(g)),
        "lines_mean": round(g.n_lines.mean(), 1), "lines_median": float(g.n_lines.median()),
        "dialogue_words_mean": round(g.dialogue_words.mean(), 1),
        "summary_words_mean": round(g.summary_words.mean(), 1),
        "speakers_mean": round(g.speakers.mean(), 2),
        "compression_mean": round(g.compression.mean(), 3),
        "share_with_time_expression": round(g.has_time_word.mean(), 3),
        "share_with_commitment_phrase": round(g.has_commitment.mean(), 3),
    }
stats["corr_dialogue_vs_summary_words"] = {
    src: round(float(np.corrcoef(g.dialogue_words, g.summary_words)[0, 1]), 3) for src, g in df.groupby("source")}
stats["corr_lines_vs_compression"] = {
    src: round(float(np.corrcoef(g.n_lines, g.compression)[0, 1]), 3) for src, g in df.groupby("source")}
(OUT / "eda_stats.json").write_text(json.dumps(stats, indent=2))
print(json.dumps(stats, indent=2))

fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
for src, g in df.groupby("source"):
    axes[0].hist(g.n_lines.clip(upper=40), bins=40, alpha=.6, label=src)
    axes[1].hist(g.summary_words.clip(upper=80), bins=40, alpha=.6, label=src)
    axes[2].scatter(g.dialogue_words.clip(upper=600), g.summary_words.clip(upper=120), s=2, alpha=.15, label=src)
axes[0].set(title="Messages per conversation", xlabel="lines (clipped at 40)", ylabel="conversations")
axes[1].set(title="Reference summary length", xlabel="words (clipped at 80)")
axes[2].set(title="Dialogue vs summary length", xlabel="dialogue words", ylabel="summary words")
for a in axes:
    a.legend()
fig.tight_layout()
fig.savefig(OUT / "eda.png", dpi=160)
print("wrote", OUT / "eda.png")
