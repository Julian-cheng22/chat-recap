# Chat Recap — RAG over a 28k-conversation chat archive

CS 6120 (Fall 2026) final project · Qingyu Cheng

Chat Recap is a retrieval-augmented system for chat conversations, served entirely by local models (Ollama):

* **Ask the chat archive** – ask a question about anything people discussed in 28,509 conversations
  (SAMSum + DialogSum). The system retrieves passages with hybrid search (BM25 + dense vectors, fused with
  reciprocal rank fusion), and a local LLM answers **only from those passages, citing them sentence by sentence**.
  Every citation is a link to the exact passage (highlighted lines) and to the original dataset row on Hugging Face.
* **Recap a chat** – paste a group chat (or upload a WhatsApp/Slack `.txt` export) and get a summary plus
  *who / what / when* action items. Retrieved archive conversations with human-written summaries are given to the
  model as examples, and every action item is tied to the chat line it came from.

### How hallucinations are caught

| Check | Where |
|---|---|
| No retrieved passage is similar enough (cosine < 0.60) → the system answers *"I could not find this in the chat archive."* instead of guessing | Ask |
| The model may also declare the question unanswerable from the sources | Ask |
| Each answer sentence must cite sources; the share of its content words found in the cited passages is shown, weakly supported sentences are flagged | Ask |
| Confidence label (high / medium / low / none) computed by code from retrieval similarity and citation support — not self-reported by the LLM | Ask, Recap |
| Each action item's line, person and deadline are checked against the chat; failing items are moved to a separate "could not verify" list | Recap |
| Names in the summary that never occur in the chat are reported | Recap |

Corner cases handled: empty / overlong input, chats without `Name:` speakers, WhatsApp/Slack timestamp prefixes,
multi-line messages, very long chats (only the most recent 8,000 characters are kept, with a warning),
malformed JSON from the model (one retry), Ollama down or a model missing (clear error in the UI),
and instructions hidden inside the chat (the prompt treats the chat as data).

## Architecture

```
            ┌──────────── offline: scripts/build_index.py ────────────┐
 HF datasets│ SAMSum + DialogSum (train+val) → 8-line passages (2-line│
 (download) │ overlap) → SQLite (dialogues, chunks, FTS5) + nomic     │
            │ embeddings (52k × 768, float16, .npy)                   │
            └─────────────────────────────────────────────────────────┘
 user ─▶ Streamlit (app.py) ─▶ pipeline.py ─▶ store.py: BM25 (FTS5) ┐
                                            dense (cosine)  ┘─ RRF ─▶ top-k passages
                                 │
                                 ├─▶ Ollama llama3.2:3b (JSON mode, temperature 0.1)
                                 └─▶ verification: citations, word support, line/person/deadline checks,
                                     confidence label ─▶ answer + clickable citations (?doc=…&lines=…)
```

## Run it

### Option A — Docker (recommended)

You need [Docker](https://docs.docker.com/get-docker/) and [Ollama](https://ollama.com/download).

```bash
ollama serve            # skip if the Ollama app is already running
docker compose up --build
```

Open <http://localhost:8501>. On the first run the container pulls `llama3.2:3b` and `nomic-embed-text`
into Ollama, downloads SAMSum and DialogSum from Hugging Face and builds the index into `./data`
(≈15 min on an Apple M4; later runs start in seconds).

On a Linux machine with an NVIDIA GPU (e.g. a GCP VM) Ollama can run in a container as well:

```bash
OLLAMA_HOST=http://ollama:11434 docker compose --profile ollama up --build
```

### Option B — local Python

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
ollama pull llama3.2:3b && ollama pull nomic-embed-text
python scripts/build_index.py     # downloads the data and builds data/
streamlit run app.py
```

### Deploy on Google Cloud (how the public demo runs)

The live demo is at **http://136.65.116.128** — a CPU-only `e2-standard-8` VM (Ubuntu 22.04) with a static IP:

```bash
curl -fsSL https://ollama.com/install.sh | sh          # native Ollama
sudo apt-get install -y docker.io
git clone https://github.com/Julian-cheng22/chat-recap && cd chat-recap
sudo docker build -t chat-recap .
sudo docker run -d --restart unless-stopped -p 80:8501 --add-host host.docker.internal:host-gateway \
  -e OLLAMA_HOST=http://host.docker.internal:11434 -v $PWD/data:/app/data chat-recap
```

Ollama must listen on the Docker bridge (`OLLAMA_HOST=0.0.0.0:11434` in its systemd unit) and the firewall must
allow TCP 80. On CPU a request takes about 8–18 s.

### Make a local run public (temporary URL)

```bash
cloudflared tunnel --url http://localhost:8501
```

prints a public `https://…trycloudflare.com` URL.

### Reproduce the analysis and evaluation

```bash
python scripts/eda.py          # results/eda_stats.json, results/eda.png
python scripts/evaluate.py     # results/eval.json, results/eval_examples.json
```

Configuration (environment variables): `OLLAMA_HOST`, `CHATRECAP_GEN_MODEL` (default `llama3.2:3b`),
`CHATRECAP_EMB_MODEL` (default `nomic-embed-text`), `CHATRECAP_TOP_K`, `CHATRECAP_DATA_DIR`.

## Repository layout

| Path | What it does |
|---|---|
| `app.py` | Streamlit UI, including the source viewer that citations link to |
| `chatrecap/pipeline.py` | `ask()` and `recap()`, prompts, verification and confidence |
| `chatrecap/store.py` | SQLite FTS5 + dense retrieval and RRF fusion |
| `chatrecap/llm.py` | Ollama client (chat + embeddings) |
| `scripts/build_index.py` | Data download, chunking and indexing |
| `scripts/eda.py`, `scripts/evaluate.py` | Data analysis and evaluation |
| `Dockerfile`, `entrypoint.sh`, `docker-compose.yml` | Container setup |

## Data and attribution

* **SAMSum** — Gliwa, Mochol, Biesek, Wawer. *SAMSum Corpus: A Human-annotated Dialogue Dataset for Abstractive
  Summarization.* Workshop on New Frontiers in Summarization, 2019. CC BY-NC-ND 4.0.
  Mirror used: <https://huggingface.co/datasets/knkarthick/samsum>
* **DialogSum** — Chen, Liu, Chen, Zhang. *DialogSum: A Real-Life Scenario Dialogue Summarization Dataset.*
  Findings of ACL 2021. Mirror used: <https://huggingface.co/datasets/knkarthick/dialogsum>
* Models: Llama 3.2 3B Instruct (Meta, Llama 3.2 Community License), nomic-embed-text v1.5 (Nomic AI, Apache 2.0),
  served with [Ollama](https://ollama.com).

The data is not stored in this repository; `scripts/build_index.py` downloads it.
