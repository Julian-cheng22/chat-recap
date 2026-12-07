"""Hybrid retrieval over the chat archive: SQLite FTS5 (BM25) + dense vectors, fused with RRF."""
import re
import sqlite3
from dataclasses import dataclass

import numpy as np

from . import config, llm

STOPWORDS = set("""a an the and or but if then so to of in on at by for with from up down out over under
is are was were be been being am do does did doing have has had having i me my we our you your he him his
she her it its they them their this that these those what which who whom whose when where why how all any
both each few more most other some such no nor not only own same than too very can will just should now
ok okay yes yeah oh hi hey hello thanks thank please also get got""".split())


def content_words(text: str) -> set[str]:
    """Lower-cased content words, crudely stemmed to their first 5 letters."""
    return {w[:5] for w in re.findall(r"[a-z0-9']+", text.lower()) if len(w) > 2 and w not in STOPWORDS}


@dataclass
class Passage:
    chunk_id: int
    doc_id: str
    source: str
    split: str
    row: int
    start_line: int
    end_line: int
    text: str
    score: float = 0.0

    @property
    def url(self) -> str:
        return config.hf_url(self.source, self.split, self.row)

    @property
    def label(self) -> str:
        return f"{self.source}/{self.split} #{self.row}, lines {self.start_line}-{self.end_line}"


class Store:
    def __init__(self, db_path=config.DB_PATH, emb_path=config.EMB_PATH):
        self.con = sqlite3.connect(str(db_path), check_same_thread=False)
        self.con.row_factory = sqlite3.Row
        self.emb = np.load(str(emb_path)).astype(np.float32)
        self.n_chunks = self.emb.shape[0]
        self.n_docs = self.con.execute("SELECT COUNT(*) FROM dialogues").fetchone()[0]

    # ---------- lookups ----------
    def passage(self, chunk_id: int, score: float = 0.0) -> Passage:
        r = self.con.execute(
            "SELECT c.id, c.doc_id, d.source, d.split, d.row, c.start_line, c.end_line, c.text "
            "FROM chunks c JOIN dialogues d ON d.doc_id = c.doc_id WHERE c.id = ?", (chunk_id,)).fetchone()
        return Passage(*r, score=score)

    def dialogue(self, doc_id: str):
        return self.con.execute("SELECT * FROM dialogues WHERE doc_id = ?", (doc_id,)).fetchone()

    # ---------- retrieval ----------
    def dense(self, query: str, n: int = 50) -> list[int]:
        q = llm.embed([query], kind="query")[0]
        scores = self.emb @ q
        top = np.argpartition(-scores, n)[:n]
        return [int(i) for i in top[np.argsort(-scores[top])]]

    def bm25(self, query: str, n: int = 50) -> list[int]:
        terms = [w for w in re.findall(r"[A-Za-z0-9]+", query.lower()) if w not in STOPWORDS and len(w) > 1]
        if not terms:
            return []
        match = " OR ".join(f'"{t}"' for t in dict.fromkeys(terms))
        rows = self.con.execute(
            "SELECT rowid FROM chunks_fts WHERE chunks_fts MATCH ? ORDER BY bm25(chunks_fts) LIMIT ?",
            (match, n)).fetchall()
        return [r[0] for r in rows]

    def search(self, query: str, k: int = config.TOP_K, method: str = "hybrid") -> list[Passage]:
        """Reciprocal-rank fusion of BM25 and dense rankings (method: hybrid | dense | bm25)."""
        rankings = []
        if method in ("hybrid", "dense"):
            rankings.append(self.dense(query))
        if method in ("hybrid", "bm25"):
            rankings.append(self.bm25(query))
        fused: dict[int, float] = {}
        for ranking in rankings:
            for rank, cid in enumerate(ranking):
                fused[cid] = fused.get(cid, 0.0) + 1.0 / (60 + rank)
        best = sorted(fused.items(), key=lambda kv: -kv[1])[:k]
        return [self.passage(cid, score) for cid, score in best]

    def similar_dialogues(self, chat_text: str, k: int = 3) -> list:
        """Distinct dialogues whose passages best match a pasted chat (used as few-shot examples)."""
        seen, out = set(), []
        for p in self.search(chat_text[:2000], k=4 * k + 4, method="dense"):
            if p.doc_id not in seen:
                seen.add(p.doc_id)
                out.append((self.dialogue(p.doc_id), p))
            if len(out) == k:
                break
        return out
