"""Thin client for the locally served Ollama models (generation + embeddings)."""
import time

import numpy as np
import requests

from . import config


def embed(texts: list[str], kind: str = "document", batch_size: int = 64) -> np.ndarray:
    """Embed texts with nomic-embed-text. kind is 'document' or 'query' (nomic task prefixes)."""
    prefix = "search_document: " if kind == "document" else "search_query: "
    out = []
    for i in range(0, len(texts), batch_size):
        batch = [prefix + t for t in texts[i:i + batch_size]]
        r = requests.post(f"{config.OLLAMA_HOST}/api/embed",
                          json={"model": config.EMB_MODEL, "input": batch, "truncate": True},
                          timeout=600)
        r.raise_for_status()
        out.append(np.asarray(r.json()["embeddings"], dtype=np.float32))
    vecs = np.vstack(out)
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-12
    return vecs


def chat(messages: list[dict], json_mode: bool = False, temperature: float = 0.1,
         num_predict: int = 400) -> tuple[str, dict]:
    """One non-streaming chat call. Returns (text, timing stats)."""
    t0 = time.perf_counter()
    body = {
        "model": config.GEN_MODEL,
        "messages": messages,
        "stream": False,
        "options": {"temperature": temperature, "num_predict": num_predict, "num_ctx": 8192, "seed": 0},
    }
    if json_mode:
        body["format"] = "json"
    r = requests.post(f"{config.OLLAMA_HOST}/api/chat", json=body, timeout=300)
    r.raise_for_status()
    data = r.json()
    stats = {
        "latency_s": round(time.perf_counter() - t0, 2),
        "prompt_tokens": data.get("prompt_eval_count"),
        "output_tokens": data.get("eval_count"),
    }
    return data["message"]["content"], stats


def health() -> dict:
    """Which of the two required models are available on the Ollama server."""
    try:
        r = requests.get(f"{config.OLLAMA_HOST}/api/tags", timeout=5)
        names = {m["name"] for m in r.json().get("models", [])}
    except requests.RequestException:
        return {"ollama": False}
    has = lambda m: any(n == m or n.startswith(m + ":") for n in names)
    return {"ollama": True, config.GEN_MODEL: has(config.GEN_MODEL), config.EMB_MODEL: has(config.EMB_MODEL)}
