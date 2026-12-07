"""Download SAMSum + DialogSum, chunk the dialogues into passages, and build the SQLite + vector index.

Usage:  python -m scripts.build_index [--limit N]
Needs a running Ollama server with nomic-embed-text pulled.
"""
import argparse
import sqlite3
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from chatrecap import config, llm  # noqa: E402


def chunk_lines(lines: list[str]):
    """Yield (start_line, end_line, text) windows; line numbers are 1-based and inclusive."""
    n = len(lines)
    start = 0
    while True:
        end = min(start + config.CHUNK_LINES, n)
        yield start + 1, end, "\n".join(lines[start:end])
        if end >= n:
            break
        start += config.CHUNK_STRIDE


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="only index N dialogues per split (for testing)")
    args = ap.parse_args()

    from datasets import load_dataset

    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    tmp_db = config.DB_PATH.with_suffix(".tmp")
    tmp_db.unlink(missing_ok=True)
    con = sqlite3.connect(tmp_db)
    con.executescript("""
        CREATE TABLE dialogues (doc_id TEXT PRIMARY KEY, source TEXT, split TEXT, row INTEGER,
                                orig_id TEXT, topic TEXT, dialogue TEXT, summary TEXT, n_lines INTEGER);
        CREATE TABLE chunks (id INTEGER PRIMARY KEY, doc_id TEXT, start_line INTEGER, end_line INTEGER, text TEXT);
        CREATE VIRTUAL TABLE chunks_fts USING fts5(text, content='chunks', content_rowid='id');
    """)

    texts = []
    for source, repo in config.DATASETS.items():
        ds = load_dataset(repo)
        for split in config.INDEX_SPLITS:
            part = ds[split]
            n = min(len(part), args.limit) if args.limit else len(part)
            for row in range(n):
                ex = part[row]
                dialogue = (ex["dialogue"] or "").replace("\r\n", "\n").strip()
                lines = [l.strip() for l in dialogue.split("\n") if l.strip()]
                if not lines:
                    continue
                doc_id = f"{source}-{split}-{row}"
                con.execute("INSERT INTO dialogues VALUES (?,?,?,?,?,?,?,?,?)",
                            (doc_id, source, split, row, str(ex["id"]), ex.get("topic"),
                             "\n".join(lines), ex["summary"], len(lines)))
                for s, e, text in chunk_lines(lines):
                    con.execute("INSERT INTO chunks (id, doc_id, start_line, end_line, text) VALUES (?,?,?,?,?)",
                                (len(texts), doc_id, s, e, text))
                    texts.append(text)
            print(f"{source}/{split}: {n} dialogues, {len(texts)} passages so far", flush=True)
    con.execute("INSERT INTO chunks_fts(chunks_fts) VALUES ('rebuild')")
    con.commit()
    con.close()

    t0 = time.time()
    vecs = []
    step = 2048
    for i in range(0, len(texts), step):
        vecs.append(llm.embed(texts[i:i + step], kind="document").astype(np.float16))
        print(f"embedded {min(i + step, len(texts))}/{len(texts)} ({time.time() - t0:.0f}s)", flush=True)
    np.save(config.EMB_PATH, np.vstack(vecs))
    tmp_db.replace(config.DB_PATH)
    print(f"done: {len(texts)} passages -> {config.DB_PATH}, {config.EMB_PATH}")


if __name__ == "__main__":
    main()
